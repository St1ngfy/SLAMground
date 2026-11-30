// main.cpp — Entry point for Rsimulator (standalone desktop build, USE_CHRONO=OFF)
//
// Architecture:
//   - SimulationManager2: physics, EKF, sensor, logging, idle/run/stop
//   - AppUI: home screen, workspace tabs, adjust panel, analytics charts,
//            Environment Laboratory with scalable draggable panels
//   - SceneVisualizer: 3D OpenGL scene (robot workspace only)
//   - GLUT callbacks: display, reshape, keyboard, mouse, idle
//
// Environment Laboratory 3D display:
//   The env-lab uses a dedicated camera (AppUI::envLabCameraMouseDown/Move/Up)
//   independent of SceneVisualizer.  renderEnvLabScene3D() draws the terrain
//   height-field mesh and ground grid; the robot workspace scene is NOT shown.
//
// Panel scaling: Ctrl++ / Ctrl-- while hovering a panel adjusts its scale.
// Panel dragging: click-drag the "≡ Controls" title bar to reposition the panel.
//
#include "SimConfig.hpp"
#include "SimulationManager2.hpp"
#include "SceneVisualizer.hpp"
#include "AppUI.hpp"
#include <GL/freeglut.h>
#include <iostream>
#include <string>
#include <chrono>
#include <cstdlib>

// ── Global singletons ─────────────────────────────────────────────────────────
static SimulationManager2 g_sim;
static AppUI               g_ui;

// Wall-clock for UI update (feedback timer, etc.)
static std::chrono::steady_clock::time_point g_last_time;

// ── GLUT callbacks ────────────────────────────────────────────────────────────

static void displayCB() {
    int W = glutGet(GLUT_WINDOW_WIDTH);
    int H = glutGet(GLUT_WINDOW_HEIGHT);

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    if (g_ui.screen_ == Screen::Workspace && g_ui.isSimTab()) {
        // ── Robot simulation 3D scene ─────────────────────────────────────────
        Rect scene = g_ui.sceneRect(W, H);

        glEnable(GL_SCISSOR_TEST);
        glScissor((int)scene.x, (int)scene.y, (int)scene.w, (int)scene.h);
        glViewport((int)scene.x, (int)scene.y, (int)scene.w, (int)scene.h);

        glMatrixMode(GL_PROJECTION); glLoadIdentity();
        gluPerspective(45.0, (double)scene.w / scene.h, 0.1, 500.0);
        glMatrixMode(GL_MODELVIEW); glLoadIdentity();

        glDisable(GL_SCISSOR_TEST);

        SceneVisualizer::renderScene3D();

        glViewport(0, 0, W, H);

    } else if (g_ui.screen_ == Screen::EnvLab) {
        // ── Environment Laboratory 3D terrain preview ─────────────────────────
        Rect scene = g_ui.envLabSceneRect(W, H);
        if (scene.w > 1 && scene.h > 1) {
            // Set up viewport/scissor for the right-side scene area
            glEnable(GL_SCISSOR_TEST);
            glScissor((int)scene.x, (int)scene.y, (int)scene.w, (int)scene.h);
            glViewport((int)scene.x, (int)scene.y, (int)scene.w, (int)scene.h);

            // 3D projection
            glMatrixMode(GL_PROJECTION); glLoadIdentity();
            gluPerspective(45.0, (double)scene.w / scene.h, 0.1, 1000.0);
            glMatrixMode(GL_MODELVIEW); glLoadIdentity();

            // Apply env-lab dedicated camera
            g_ui.applyEnvLabCamera();

            // Keep scissor ENABLED so terrain stays in its viewport
            // Render terrain scene (ground + height-field mesh)
            g_ui.renderEnvLabScene3D();

            glDisable(GL_SCISSOR_TEST);
            glViewport(0, 0, W, H);
        }
    }

    // ── 2D UI overlay on top of everything ────────────────────────────────────
    g_ui.draw(W, H);

    glutSwapBuffers();
}

static void reshapeCB(int w, int h) {
    glViewport(0, 0, w, h);
    glClearColor(0.08f, 0.09f, 0.11f, 1.0f);
}

static void keyboardCB(unsigned char key, int /*x*/, int /*y*/) {
    // ESC always handled
    if (key == 27) {
        if (g_ui.screen_ == Screen::EnvLab) {
            g_ui.screen_ = Screen::Home;
        } else if (g_ui.screen_ == Screen::SlamWorkspace) {
            g_ui.screen_ = Screen::Home;
        } else if (g_sim.isRunning()) {
            g_sim.stopRun();
        } else if (g_ui.screen_ == Screen::Workspace) {
            g_ui.screen_ = Screen::Home;
        } else {
            glutLeaveMainLoop(); return;
        }
        glutPostRedisplay();
        return;
    }

    bool ctrl = (glutGetModifiers() & GLUT_ACTIVE_CTRL) != 0;

    // If the UI absorbs the key, skip simulation handling
    if (g_ui.onKey(key, ctrl)) {
        glutPostRedisplay();
        return;
    }

    // Pass to simulation (movement controls, pause)
    g_sim.handleKey(key);
    glutPostRedisplay();
}

static void specialCB(int key, int /*x*/, int /*y*/) {
    bool ctrl = (glutGetModifiers() & GLUT_ACTIVE_CTRL) != 0;
    // Ctrl+Up/Down also scale the focused panel
    if (ctrl) {
        if (key == GLUT_KEY_UP)   { g_ui.onKey('+', true); glutPostRedisplay(); return; }
        if (key == GLUT_KEY_DOWN) { g_ui.onKey('-', true); glutPostRedisplay(); return; }
    }
    // Arrow keys → WASD for robot
    switch (key) {
    case GLUT_KEY_UP:    g_sim.handleKey('w'); break;
    case GLUT_KEY_DOWN:  g_sim.handleKey('s'); break;
    case GLUT_KEY_LEFT:  g_sim.handleKey('a'); break;
    case GLUT_KEY_RIGHT: g_sim.handleKey('d'); break;
    }
    glutPostRedisplay();
}

static void mouseCB(int button, int state, int x, int y) {
    int W = glutGet(GLUT_WINDOW_WIDTH);
    int H = glutGet(GLUT_WINDOW_HEIGHT);
    int fy = H - y;  // flip Y to UI coords (0=bottom)

    if (state == GLUT_DOWN) {
        if (g_ui.screen_ == Screen::Workspace && g_ui.isSimTab()) {
            // Check if click is in the robot 3D scene area
            Rect scene = g_ui.sceneRect(W, H);
            if (fy >= (int)scene.y && fy <= (int)(scene.y + scene.h) &&
                x  >= (int)scene.x && x  <= (int)(scene.x + scene.w)) {
                SceneVisualizer::mouseEvent(button, state, x, y);
                return;
            }
        } else if (g_ui.screen_ == Screen::EnvLab) {
            Rect scene = g_ui.envLabSceneRect(W, H);
            bool in_scene = (fy >= (int)scene.y && fy <= (int)(scene.y + scene.h) &&
                              x  >= (int)scene.x && x  <= (int)(scene.x + scene.w));
            if (in_scene && button == GLUT_LEFT_BUTTON) {
                g_ui.envLabCameraMouseDown(x, y);
                return;
            }
            if (in_scene && button == GLUT_RIGHT_BUTTON) {
                g_ui.envLabCameraPanDown(x, y);
                return;
            }
        }
        // Otherwise: UI click
        g_ui.onClick(x, y, H);
        glutPostRedisplay();
    }

    if (state == GLUT_UP) {
        g_ui.onMouseUp(x, y, H);
        g_ui.envLabCameraMouseUp();
    }

    // Scroll wheel zoom
    if (button == 3 || button == 4) {
        if (g_ui.screen_ == Screen::EnvLab) {
            Rect scene = g_ui.envLabSceneRect(W, H);
            if (fy >= (int)scene.y && fy <= (int)(scene.y + scene.h) &&
                x  >= (int)scene.x && x  <= (int)(scene.x + scene.w)) {
                g_ui.envLabCameraZoom(button == 3 ? 1 : -1);
            }
        } else {
            SceneVisualizer::mouseEvent(button, state, x, y);
        }
        glutPostRedisplay();
    }
}

static void motionCB(int x, int y) {
    // Active (button-down) motion
    if (g_ui.screen_ == Screen::EnvLab) {
        g_ui.envLabCameraMouseMove(x, y);
        g_ui.onMouseMove(x, y, glutGet(GLUT_WINDOW_HEIGHT));
    } else {
        SceneVisualizer::motionEvent(x, y);
        g_ui.onMouseMove(x, y, glutGet(GLUT_WINDOW_HEIGHT));
    }
    glutPostRedisplay();
}

static void passiveMotionCB(int x, int y) {
    g_ui.onMouseMove(x, y, glutGet(GLUT_WINDOW_HEIGHT));
    glutPostRedisplay();
}

static void idleCB() {
    // Update UI timer
    auto now = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(now - g_last_time).count();
    g_last_time = now;
    if (dt > 0.1) dt = 0.1;  // cap to avoid large jumps after pauses
    g_ui.update(dt);

    bool needs_redraw = false;

    if (g_ui.screen_ == Screen::EnvLab) {
        // Env lab: step environment at a fixed 50 Hz
        static double env_accum = 0.0;
        env_accum += dt;
        static constexpr double ENV_DT = 0.02;
        while (env_accum >= ENV_DT) {
            if (g_ui.stepEnvLab(ENV_DT)) needs_redraw = true;
            env_accum -= ENV_DT;
        }
        // Always redraw in env-lab when initialized (camera may change)
        if (g_ui.els_.initialized) needs_redraw = true;
    } else {
        // Advance robot simulation
        bool sim_advanced = g_sim.step();
        needs_redraw = sim_advanced;
    }

    if (needs_redraw || g_ui.feedback_timer_ > 0 || g_ui.els_.feedback_timer > 0) {
        glutPostRedisplay();
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────
int main(int argc, char** argv) {
    // ── Config ───────────────────────────────────────────────────────────────
    std::string config_path = "config/default.json";
    if (argc > 1) config_path = argv[1];

    SimConfig cfg;
    cfg.loadFromFile(config_path);

    std::cout << "Rsimulator — Stochastic Robot Motion and State Estimation\n";
    std::cout << "Config: " << config_path << "\n";
    std::cout << "Physics dt:   " << cfg.physics_dt       << " s\n";
    std::cout << "EKF dt:       " << cfg.ekf_predict_dt   << " s\n";
    std::cout << "Sensor dt:    " << cfg.sensor_dt         << " s\n";
    std::cout << "Process σ_xy: " << cfg.process_noise_xy
              << "  σ_θ: " << cfg.process_noise_th << "\n";
    std::cout << "Sensor σ_xy:  " << cfg.sensor_noise_xy
              << "  σ_θ: " << cfg.sensor_noise_th << "\n";
    std::cout << "Seed: " << cfg.random_seed << "\n\n";

    // Font notice
    std::string font_dir = "assets/fonts";
    const char* env_fd = std::getenv("RSIM_FONT_DIR");
    if (env_fd) font_dir = env_fd;
    std::cout << "[Font] Apercu font directory: " << font_dir << "\n";
    std::cout << "[Font] Place Apercu-Regular.ttf and Apercu-Bold.ttf there to enable.\n";
    std::cout << "[Font] Using GLUT system bitmap fonts as fallback.\n\n";

    // ── Init simulation ───────────────────────────────────────────────────────
    if (!g_sim.init(cfg)) {
        std::cerr << "Failed to initialise simulation.\n";
        return 1;
    }
    SimulationManager2::instance_ = &g_sim;

    // ── Init GLUT ─────────────────────────────────────────────────────────────
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
    glutInitWindowSize(1280, 800);
    glutCreateWindow("Rsimulator");

    glEnable(GL_DEPTH_TEST);
    glClearColor(0.08f, 0.09f, 0.11f, 1.0f);

    // Simple directional lighting (for 3D scene)
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    GLfloat amb[]  = {0.25f, 0.25f, 0.25f, 1.0f};
    GLfloat diff[] = {0.85f, 0.85f, 0.85f, 1.0f};
    GLfloat spec[] = {0.1f,  0.1f,  0.1f,  1.0f};
    GLfloat lpos[] = {5.0f, 10.0f, 5.0f, 0.0f};  // directional, slightly above
    glLightfv(GL_LIGHT0, GL_AMBIENT,  amb);
    glLightfv(GL_LIGHT0, GL_DIFFUSE,  diff);
    glLightfv(GL_LIGHT0, GL_SPECULAR, spec);
    glLightfv(GL_LIGHT0, GL_POSITION, lpos);
    glEnable(GL_COLOR_MATERIAL);
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);
    glShadeModel(GL_SMOOTH);

    // ── Init scene visualizer ─────────────────────────────────────────────────
    SceneVisualizer& vis = g_sim.visualizer();
    vis.addLandmarks(SimulationManager2::LANDMARKS);
    SceneVisualizer::instance_ = &vis;
    vis.paused = false;
    vis.onKeyDown = [](int k) { g_sim.handleKey(k); };

    // ── Init AppUI ────────────────────────────────────────────────────────────
    g_ui.init(&g_sim);

    // ── Register GLUT callbacks ────────────────────────────────────────────────
    glutDisplayFunc    (displayCB);
    glutReshapeFunc    (reshapeCB);
    glutKeyboardFunc   (keyboardCB);
    glutSpecialFunc    (specialCB);
    glutMouseFunc      (mouseCB);
    glutMotionFunc     (motionCB);
    glutPassiveMotionFunc(passiveMotionCB);
    glutIdleFunc       (idleCB);

    g_last_time = std::chrono::steady_clock::now();

    std::cout << "Controls (workspace, Simulation tab):\n";
    std::cout << "  Click 'Run'  : start experiment\n";
    std::cout << "  W/S/A/D/Q/E  : move robot (Controlled mode)\n";
    std::cout << "  P            : pause/resume\n";
    std::cout << "  ESC          : back / quit\n\n";
    std::cout << "Environment Laboratory:\n";
    std::cout << "  LMB drag (scene): orbit camera\n";
    std::cout << "  Scroll (scene)  : zoom\n";
    std::cout << "  LMB drag (title bar): move panel\n";
    std::cout << "  Ctrl + / -      : scale panel (hover over panel first)\n\n";

    glutMainLoop();
    return 0;
}
