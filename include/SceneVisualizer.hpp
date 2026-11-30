// SceneVisualizer.hpp — Minimalist OpenGL/FreeGLUT 3D renderer
// Visual design: clean scientific style, geometric primitives, particle-like trails.
// No textures, no advanced lighting, low-polygon geometry.
//
// Rendering elements:
//  - Ground plane with subtle grid (grey lines)
//  - Static landmark spheres (small yellow dots)
//  - True robot: solid blue box
//  - Estimated robot: translucent orange box
//  - True trajectory: connected red dots (bounded ring buffer)
//  - Estimated trajectory: connected green dots (bounded ring buffer)
//  - Heading arrow (short line from robot center toward forward direction)
//  - Covariance ellipse (when valid, thin white outline at 95% confidence)
//  - HUD text: sim time, RMSE, control hints
//
// Camera: orbit via mouse drag, zoom via scroll wheel.
#pragma once
#include <GL/freeglut.h>
#include <Eigen/Dense>
#include <vector>
#include <deque>
#include <cmath>
#include <string>
#include <functional>
#include "RigidBody.hpp"

struct RobotVisState {
    double x{0}, y{0}, z{0};   // position
    double yaw{0};              // heading (rad)
    double half_w{0.25}, half_h{0.15}, half_l{0.4}; // box half-dims
};

struct EllipsePoint { float x, z; };

class SceneVisualizer {
public:
    // Shared render state (written by sim thread, read by GLUT)
    RobotVisState true_pose;
    RobotVisState est_pose;
    std::deque<std::pair<float,float>> true_trail;   // (x,z)
    std::deque<std::pair<float,float>> est_trail;    // (x,z)
    std::vector<std::pair<float,float>> landmarks;   // (x,z)
    std::vector<EllipsePoint>           cov_ellipse; // 2D ellipse in xz plane

    bool show_true_trail{true};
    bool show_est_trail{true};
    bool trail_persistent{true};   // when true, trail never pops old points
    bool paused{false};
    bool reset_requested{false};

    double sim_time{0.0};
    double rmse{0.0};
    int    max_trail{500};

    // Key callbacks (set by SimulationManager)
    std::function<void(int)> onKeyDown;

    // Legacy init (standalone direct GLUT mode, kept for compatibility)
    void init(int argc, char** argv, const std::string& title) {
        glutInit(&argc, argv);
        glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
        glutInitWindowSize(1024, 768);
        glutCreateWindow(title.c_str());

        glEnable(GL_DEPTH_TEST);
        glClearColor(0.08f, 0.09f, 0.11f, 1.0f);

        // Simple directional lighting
        glEnable(GL_LIGHTING);
        glEnable(GL_LIGHT0);
        GLfloat amb[]  = {0.2f, 0.2f, 0.2f, 1.0f};
        GLfloat diff[] = {0.8f, 0.8f, 0.8f, 1.0f};
        GLfloat pos[]  = {1.0f, 4.0f, 1.0f, 0.0f};
        glLightfv(GL_LIGHT0, GL_AMBIENT,  amb);
        glLightfv(GL_LIGHT0, GL_DIFFUSE,  diff);
        glLightfv(GL_LIGHT0, GL_POSITION, pos);
        glEnable(GL_COLOR_MATERIAL);
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);

        glutDisplayFunc (&SceneVisualizer::displayCB);
        glutReshapeFunc (&SceneVisualizer::reshapeCB);
        glutKeyboardFunc(&SceneVisualizer::keyboardCB);
        glutSpecialFunc (&SceneVisualizer::specialCB);
        glutMotionFunc  (&SceneVisualizer::motionCB);
        glutMouseFunc   (&SceneVisualizer::mouseCB);
        glutPassiveMotionFunc(nullptr);

        instance_ = this;
    }

    // ── Static entry points for use by AppUI / main.cpp ──────────────────────
    // Render only the 3D scene (called after the viewport has already been set up
    // by the caller). Does NOT call glClear or glutSwapBuffers.
    static void renderScene3D() {
        auto* s = instance_;
        if (!s) return;
        s->applyCamera();
        drawGround();
        drawLandmarks(s->landmarks);
        if (s->show_true_trail) drawTrail(s->true_trail, 0.9f, 0.3f, 0.3f);
        if (s->show_est_trail)  drawTrail(s->est_trail,  0.3f, 0.9f, 0.3f);
        drawEllipse(s->cov_ellipse);
        drawRobot(s->true_pose, 0.28f, 0.52f, 0.92f, 1.0f);
        drawRobot(s->est_pose,  0.95f, 0.58f, 0.15f, 0.55f);
        drawHUD(s->sim_time, s->rmse, s->paused);
    }

    static void mouseEvent(int button, int state, int x, int y) {
        if (!instance_) return;
        mouseCB(button, state, x, y);
    }

    static void motionEvent(int x, int y) {
        if (!instance_) return;
        motionCB(x, y);
    }

    // Call from main loop to trigger redraw
    void refresh() { glutPostRedisplay(); }

    void addLandmarks(const std::vector<std::pair<float,float>>& lm) {
        landmarks = lm;
    }

    void updateTruePose(double x, double y, double z, double yaw) {
        true_pose.x=x; true_pose.y=y; true_pose.z=z; true_pose.yaw=yaw;
        if (show_true_trail) {
            true_trail.emplace_back((float)x,(float)z);
            if (!trail_persistent && (int)true_trail.size() > max_trail)
                true_trail.pop_front();
        }
    }

    void updateEstPose(double x, double y_est, double z, double yaw) {
        est_pose.x=x; est_pose.y=y_est; est_pose.z=z; est_pose.yaw=yaw;
        if (show_est_trail) {
            est_trail.emplace_back((float)x,(float)z);
            if (!trail_persistent && (int)est_trail.size() > max_trail)
                est_trail.pop_front();
        }
    }

    void updateCovEllipse(const Eigen::Matrix2d& Pxy, double cx, double cz) {
        // 95% confidence: chi2(2) = 5.991
        // Compute eigenvalues/vectors of Pxy
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(Pxy);
        if (es.info() != Eigen::Success) { cov_ellipse.clear(); return; }
        Eigen::Vector2d evals = es.eigenvalues();
        Eigen::Matrix2d evecs = es.eigenvectors();
        if (evals(0) < 0 || evals(1) < 0) { cov_ellipse.clear(); return; }
        double a = std::sqrt(5.991 * evals(1));  // semi-major
        double b = std::sqrt(5.991 * evals(0));  // semi-minor
        Eigen::Vector2d v0 = evecs.col(1); // major axis direction
        double angle = std::atan2(v0(1), v0(0));
        cov_ellipse.resize(64);
        for (int i = 0; i < 64; ++i) {
            double t = 2*M_PI*i/64.0;
            double lx = a*std::cos(t)*std::cos(angle) - b*std::sin(t)*std::sin(angle) + cx;
            double lz = a*std::cos(t)*std::sin(angle) + b*std::sin(t)*std::cos(angle) + cz;
            cov_ellipse[i] = {(float)lx, (float)lz};
        }
    }

    // Note: instance_ is public so AppUI/main.cpp can set it directly.
    static SceneVisualizer* instance_;

private:

    // Camera state
    float cam_theta_{ 30.0f};  // elevation (degrees)
    float cam_phi_  {-30.0f};  // azimuth  (degrees)
    float cam_dist_ { 15.0f};
    float cam_tx_   {  0.0f};
    float cam_tz_   {  0.0f};
    int   mouse_x_{0}, mouse_y_{0};
    bool  mouse_drag_{false};

    // ── Drawing helpers ──────────────────────────────────────────────────────

    static void drawBox(double hx, double hy, double hz, bool wire) {
        if (wire) {
            // Draw only the edges
            glDisable(GL_LIGHTING);
            glBegin(GL_LINE_LOOP);
            glVertex3d(-hx,-hy,-hz); glVertex3d( hx,-hy,-hz);
            glVertex3d( hx, hy,-hz); glVertex3d(-hx, hy,-hz);
            glEnd();
            glBegin(GL_LINE_LOOP);
            glVertex3d(-hx,-hy, hz); glVertex3d( hx,-hy, hz);
            glVertex3d( hx, hy, hz); glVertex3d(-hx, hy, hz);
            glEnd();
            glBegin(GL_LINES);
            for (int s : {-1,1}) for (int t : {-1,1}) {
                glVertex3d(s*hx,-hy,t*hz); glVertex3d(s*hx,hy,t*hz);
            }
            glEnd();
            glEnable(GL_LIGHTING);
        } else {
            // Filled
            double x=hx,y=hy,z=hz;
            static const double n[][3] = {{0,0,-1},{0,0,1},{-1,0,0},{1,0,0},{0,-1,0},{0,1,0}};
            static const double v[8][3] = {
                {-x,-y,-z},{x,-y,-z},{x,y,-z},{-x,y,-z},
                {-x,-y, z},{x,-y, z},{x,y, z},{-x,y, z}
            };
            static const int f[6][4] = {
                {0,1,2,3},{4,7,6,5},{0,3,7,4},{1,5,6,2},{0,4,5,1},{3,2,6,7}
            };
            glBegin(GL_QUADS);
            for (int i=0;i<6;i++) {
                glNormal3dv(n[i]);
                for (int j=0;j<4;j++) glVertex3dv(v[f[i][j]]);
            }
            glEnd();
        }
    }

    // Draw the robot box and a heading arrow.
    //
    // Convention: glRotatef(theta_deg, 0,1,0) is a Y-axis rotation.
    // After that rotation, local +X maps to world { cos(theta), 0, -sin(theta) },
    // which is exactly the forward direction used by MobileRobot and MotionModel.
    // The heading arrow therefore points along +X in local space.
    //
    // Box geometry: half_l (0.4) is the Z half-extent, half_w (0.25) is X.
    // The box is wider along Z (depth) than X (width), so we swap the box
    // half-extents when drawing so the long axis visually aligns with the
    // forward (+X local) direction: pass half_l as the X half-extent.
    static void drawRobot(const RobotVisState& r, float cr, float cg, float cb, float alpha) {
        glPushMatrix();
        glTranslatef((float)r.x, (float)r.y + (float)r.half_h, (float)r.z);
        // Y-axis rotation: local +X becomes the forward direction in world space
        glRotatef((float)(r.yaw * 180.0 / M_PI), 0, 1, 0);

        // Body: draw with long axis along X (forward) and short axis along Z
        if (alpha < 1.0f) {
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glColor4f(cr, cg, cb, alpha);
        } else {
            glColor3f(cr, cg, cb);
        }
        drawBox(r.half_l, r.half_h, r.half_w, false);  // long axis = X (forward)
        if (alpha < 1.0f) glDisable(GL_BLEND);

        // Heading arrow: points along +X local (= forward direction)
        glDisable(GL_LIGHTING);
        glColor3f(1.0f, 1.0f, 0.2f);
        glLineWidth(2.0f);
        glBegin(GL_LINES);
        glVertex3f(0, 0, 0);
        glVertex3f((float)(r.half_l * 1.8f), 0, 0);  // +X = forward
        glEnd();
        glLineWidth(1.0f);
        glEnable(GL_LIGHTING);

        glPopMatrix();
    }

    // ── Ground grid ──────────────────────────────────────────────────────────
    static void drawGround() {
        glDisable(GL_LIGHTING);
        // Solid ground
        glColor3f(0.13f, 0.15f, 0.17f);
        glBegin(GL_QUADS);
        glVertex3f(-30,0,-30); glVertex3f(30,0,-30);
        glVertex3f(30,0, 30);  glVertex3f(-30,0,30);
        glEnd();
        // Grid lines
        glColor3f(0.22f, 0.24f, 0.28f);
        glBegin(GL_LINES);
        for (int i=-30; i<=30; i+=2) {
            glVertex3f((float)i,0.001f,-30); glVertex3f((float)i,0.001f, 30);
            glVertex3f(-30,0.001f,(float)i); glVertex3f(30, 0.001f,(float)i);
        }
        glEnd();
        // Origin axes
        glLineWidth(2.0f);
        glColor3f(0.9f,0.2f,0.2f); glBegin(GL_LINES); glVertex3f(0,0.01f,0); glVertex3f(1,0.01f,0); glEnd();
        glColor3f(0.2f,0.9f,0.2f); glBegin(GL_LINES); glVertex3f(0,0.01f,0); glVertex3f(0,1.01f,0); glEnd();
        glColor3f(0.2f,0.2f,0.9f); glBegin(GL_LINES); glVertex3f(0,0.01f,0); glVertex3f(0,0.01f,1); glEnd();
        glLineWidth(1.0f);
        glEnable(GL_LIGHTING);
    }

    // ── Landmarks ────────────────────────────────────────────────────────────
    static void drawLandmarks(const std::vector<std::pair<float,float>>& lm) {
        glDisable(GL_LIGHTING);
        glColor3f(0.9f, 0.8f, 0.1f);
        for (auto& [x, z] : lm) {
            glPushMatrix();
            glTranslatef(x, 0.1f, z);
            glutSolidSphere(0.15, 8, 6);
            glPopMatrix();
        }
        glEnable(GL_LIGHTING);
    }

    // ── Trail ────────────────────────────────────────────────────────────────
    static void drawTrail(const std::deque<std::pair<float,float>>& trail,
                          float r, float g, float b) {
        if (trail.size() < 2) return;
        glDisable(GL_LIGHTING);
        // Connected line segments
        glColor3f(r, g, b);
        glLineWidth(1.5f);
        glBegin(GL_LINE_STRIP);
        for (auto& [x,z] : trail) glVertex3f(x, 0.05f, z);
        glEnd();
        // Dot markers every 10 points
        glPointSize(3.5f);
        glBegin(GL_POINTS);
        int i=0;
        for (auto& [x,z] : trail) { if (i++%10==0) glVertex3f(x,0.06f,z); }
        glEnd();
        glLineWidth(1.0f);
        glPointSize(1.0f);
        glEnable(GL_LIGHTING);
    }

    // ── Covariance ellipse ────────────────────────────────────────────────────
    static void drawEllipse(const std::vector<EllipsePoint>& pts) {
        if (pts.size() < 3) return;
        glDisable(GL_LIGHTING);
        glColor3f(0.85f, 0.85f, 0.85f);
        glLineWidth(1.0f);
        glBegin(GL_LINE_LOOP);
        for (auto& p : pts) glVertex3f(p.x, 0.08f, p.z);
        glEnd();
        glEnable(GL_LIGHTING);
    }

    // ── HUD text ─────────────────────────────────────────────────────────────
    static void drawText(float x, float y, const std::string& s) {
        glRasterPos2f(x, y);
        for (char c : s) glutBitmapCharacter(GLUT_BITMAP_HELVETICA_12, c);
    }

    static void drawHUD(double sim_time, double rmse, bool paused) {
        int w = glutGet(GLUT_WINDOW_WIDTH);
        int h = glutGet(GLUT_WINDOW_HEIGHT);

        glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity();
        glOrtho(0,w,0,h,-1,1);
        glMatrixMode(GL_MODELVIEW);  glPushMatrix(); glLoadIdentity();
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_LIGHTING);

        auto line = [&](float x, float y, const std::string& s) {
            glColor3f(0.75f,0.82f,0.90f);
            drawText(x, y, s);
        };

        char buf[128];
        snprintf(buf, sizeof(buf), "Time: %.2fs  RMSE: %.3fm%s",
                 sim_time, rmse, paused ? "  [PAUSED]" : "");
        line(10, h-20, buf);
        line(10, h-36, "WASD: drive  Q/E: turn  P: pause  R: reset  T: toggle trails  ESC: quit");
        line(10, h-52, "Mouse: orbit camera  Scroll: zoom");

        // Legend
        glColor3f(0.3f,0.5f,0.9f);  drawText(w-180.0f, h-20, "TRUE robot");
        glColor3f(0.9f,0.55f,0.1f); drawText(w-180.0f, h-36, "ESTIMATED robot");
        glColor3f(0.9f,0.3f,0.3f);  drawText(w-180.0f, h-52, "True trail");
        glColor3f(0.3f,0.9f,0.3f);  drawText(w-180.0f, h-68, "Est. trail");

        glEnable(GL_DEPTH_TEST);
        glEnable(GL_LIGHTING);
        glMatrixMode(GL_PROJECTION); glPopMatrix();
        glMatrixMode(GL_MODELVIEW);  glPopMatrix();
    }

    // ── Camera ────────────────────────────────────────────────────────────────
    void applyCamera() const {
        float theta = cam_theta_ * (float)M_PI / 180.0f;
        float phi   = cam_phi_   * (float)M_PI / 180.0f;
        float ex = cam_dist_ * std::cos(theta) * std::sin(phi);
        float ey = cam_dist_ * std::sin(theta);
        float ez = cam_dist_ * std::cos(theta) * std::cos(phi);
        // Look at robot (track)
        float lx = (float)instance_->true_pose.x + cam_tx_;
        float lz = (float)instance_->true_pose.z + cam_tz_;
        gluLookAt(lx+ex, ey, lz+ez,
                  lx,    0,  lz,
                  0, 1, 0);
    }

    // ── Static GLUT callbacks ─────────────────────────────────────────────────
    static void displayCB() {
        auto* s = instance_;
        if (!s) return;
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        int w = glutGet(GLUT_WINDOW_WIDTH);
        int h = glutGet(GLUT_WINDOW_HEIGHT);
        gluPerspective(45.0, (double)w/h, 0.1, 500.0);
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
        s->applyCamera();

        drawGround();
        drawLandmarks(s->landmarks);
        if (s->show_true_trail) drawTrail(s->true_trail, 0.9f, 0.3f, 0.3f);
        if (s->show_est_trail)  drawTrail(s->est_trail,  0.3f, 0.9f, 0.3f);
        drawEllipse(s->cov_ellipse);

        // True robot (solid blue)
        drawRobot(s->true_pose,
                  0.28f, 0.52f, 0.92f, 1.0f);
        // Estimated robot (translucent orange)
        drawRobot(s->est_pose,
                  0.95f, 0.58f, 0.15f, 0.55f);

        drawHUD(s->sim_time, s->rmse, s->paused);

        glutSwapBuffers();
    }

    static void reshapeCB(int w, int h) {
        glViewport(0, 0, w, h);
    }

    static void keyboardCB(unsigned char key, int, int) {
        if (instance_ && instance_->onKeyDown) instance_->onKeyDown((int)key);
    }

    static void specialCB(int key, int, int) {
        if (!instance_) return;
        // Arrow keys: map to WASD equivalents
        if (key == GLUT_KEY_UP)    { if(instance_->onKeyDown) instance_->onKeyDown('w'); }
        if (key == GLUT_KEY_DOWN)  { if(instance_->onKeyDown) instance_->onKeyDown('s'); }
        if (key == GLUT_KEY_LEFT)  { if(instance_->onKeyDown) instance_->onKeyDown('a'); }
        if (key == GLUT_KEY_RIGHT) { if(instance_->onKeyDown) instance_->onKeyDown('d'); }
    }

    static void mouseCB(int button, int state, int x, int y) {
        if (!instance_) return;
        if (button == GLUT_LEFT_BUTTON) {
            instance_->mouse_drag_ = (state == GLUT_DOWN);
            instance_->mouse_x_ = x; instance_->mouse_y_ = y;
        }
        // Scroll wheel zoom
        if (button == 3) instance_->cam_dist_ = std::max(2.0f, instance_->cam_dist_ - 0.5f);
        if (button == 4) instance_->cam_dist_ += 0.5f;
    }

    static void motionCB(int x, int y) {
        if (!instance_ || !instance_->mouse_drag_) return;
        int dx = x - instance_->mouse_x_;
        int dy = y - instance_->mouse_y_;
        instance_->cam_phi_   += dx * 0.3f;
        instance_->cam_theta_ += dy * 0.3f;
        instance_->cam_theta_ = std::max(-89.0f, std::min(89.0f, instance_->cam_theta_));
        instance_->mouse_x_ = x; instance_->mouse_y_ = y;
        glutPostRedisplay();
    }
};

// Static instance pointer — single window only
inline SceneVisualizer* SceneVisualizer::instance_ = nullptr;
