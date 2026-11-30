// ChronoVisualizer.hpp — Chrono::Irrlicht-based 3D renderer + EKF overlays (Chrono 8.0)
// Uses ChVisualSystemIrrlicht for the main 3D scene (robot, ground, landmarks)
// and chrono::irrlicht::tools::drawPolyline for custom trajectory/ellipse overlays.
// Keyboard input via Irrlicht IEventReceiver.
#pragma once

#include "ChronoWorld.hpp"
#include "chrono_irrlicht/ChVisualSystemIrrlicht.h"
#include "chrono_irrlicht/ChIrrTools.h"
#include "chrono/assets/ChBoxShape.h"
#include "chrono/assets/ChVisualMaterial.h"
#include "chrono/assets/ChVisualModel.h"
#include "chrono/assets/ChColor.h"

#include <Eigen/Dense>
#include <deque>
#include <vector>
#include <string>
#include <functional>
#include <cmath>
#include <sstream>
#include <iomanip>

using namespace chrono;
using namespace chrono::irrlicht;

// ── Keyboard event receiver ───────────────────────────────────────────────────
class RobotEventReceiver : public irr::IEventReceiver {
public:
    std::function<void(irr::EKEY_CODE, bool)> onKey;
    bool OnEvent(const irr::SEvent& ev) override {
        if (ev.EventType == irr::EET_KEY_INPUT_EVENT) {
            if (onKey) onKey(ev.KeyInput.Key, ev.KeyInput.PressedDown);
        }
        return false;
    }
};

// ── ChronoVisualizer ───────────────────────────────────────────────────────────
class ChronoVisualizer {
public:
    bool paused{false};
    bool show_true_trail{true};
    bool show_est_trail{true};
    double sim_time{0.0};
    double rmse{0.0};
    int    max_trail{500};
    std::function<void(irr::EKEY_CODE)> onSimKey;

    void init(ChSystemNSC& sys, const std::string& title = "Robotics Simulator") {
        vis_.SetWindowTitle(title);
        vis_.SetWindowSize(1024, 768);
        vis_.SetCameraVertical(CameraVerticalDir::Y);
        vis_.AttachSystem(&sys);
        vis_.Initialize();
        vis_.AddCamera(ChVector<>(-8, 6, -12), ChVector<>(0, 0, 0));
        vis_.AddTypicalLights();

        // Estimated-pose body (translucent orange box, manually positioned)
        est_body_ = chrono_types::make_shared<ChBody>();
        est_body_->SetBodyFixed(true);
        est_body_->SetPos(ChVector<>(0, 0.15, 0));
        {
            auto shape = chrono_types::make_shared<ChBoxShape>(0.5, 0.3, 0.8);
            auto mat   = chrono_types::make_shared<ChVisualMaterial>();
            mat->SetDiffuseColor(ChColor(0.95f, 0.58f, 0.15f));
            mat->SetOpacity(0.55f);
            shape->AddMaterial(mat);
            est_body_->AddVisualShape(shape);
        }
        sys.Add(est_body_);
        vis_.BindItem(est_body_);

        // Landmark spheres (fixed yellow boxes)
        static const std::pair<float,float> LM[] = {
            {5.f,5.f},{-4.f,6.f},{3.f,-5.f},{-6.f,-3.f},{8.f,1.f},{0.f,8.f}
        };
        auto lmat = chrono_types::make_shared<ChVisualMaterial>();
        lmat->SetDiffuseColor(ChColor(0.9f, 0.8f, 0.1f));
        for (auto& [x, z] : LM) {
            auto lb = chrono_types::make_shared<ChBodyEasyBox>(0.3,0.3,0.3,1000,true,false);
            lb->SetBodyFixed(true);
            lb->SetPos(ChVector<>(x, 0.15f, z));
            if (lb->GetVisualModel()) {
                auto shape = lb->GetVisualShape(0);
                if (shape) shape->AddMaterial(lmat);
            }
            sys.Add(lb);
            vis_.BindItem(lb);
        }

        receiver_.onKey = [this](irr::EKEY_CODE k, bool down) {
            if (!down) return;
            if (onSimKey) onSimKey(k);
        };
        vis_.GetDevice()->setEventReceiver(&receiver_);
    }

    bool Run() { return vis_.Run(); }

    void beginScene() {
        vis_.BeginScene(true, true, ChColor(0.08f, 0.09f, 0.11f));
    }

    void render() {
        vis_.Render();
        // Trajectories
        if (show_true_trail && true_pts_.size() >= 2) {
            std::vector<ChVector<>> pts(true_pts_.begin(), true_pts_.end());
            tools::drawPolyline(&vis_, pts, ChColor(0.9f, 0.3f, 0.3f), true);
        }
        if (show_est_trail && est_pts_.size() >= 2) {
            std::vector<ChVector<>> pts(est_pts_.begin(), est_pts_.end());
            tools::drawPolyline(&vis_, pts, ChColor(0.3f, 0.9f, 0.3f), true);
        }
        // Covariance ellipse
        if (cov_pts_.size() >= 3) {
            std::vector<ChVector<>> cp(cov_pts_.begin(), cov_pts_.end());
            cp.push_back(cp.front());
            tools::drawPolyline(&vis_, cp, ChColor(0.85f, 0.85f, 0.85f), true);
        }
        drawHUD();
    }

    void endScene() { vis_.EndScene(); }

    void updateTruePose(double x, double y, double z, double /*yaw*/) {
        true_pts_.emplace_back(x, y + 0.01, z);
        if ((int)true_pts_.size() > max_trail) true_pts_.pop_front();
    }

    void updateEstPose(double ex, double ez, double eyaw, double half_h) {
        ChVector<> pos(ex, half_h, ez);
        ChQuaternion<> rot;
        rot.Q_from_AngY(eyaw);
        est_body_->SetPos(pos);
        est_body_->SetRot(rot);
        est_pts_.emplace_back(ex, half_h + 0.02, ez);
        if ((int)est_pts_.size() > max_trail) est_pts_.pop_front();
    }

    void updateCovEllipse(const Eigen::Matrix2d& Pxy, double cx, double cz) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(Pxy);
        if (es.info() != Eigen::Success || es.eigenvalues()(0) < 0)
            { cov_pts_.clear(); return; }
        double a = std::sqrt(5.991 * es.eigenvalues()(1));
        double b = std::sqrt(5.991 * es.eigenvalues()(0));
        Eigen::Vector2d v0 = es.eigenvectors().col(1);
        double angle = std::atan2(v0(1), v0(0));
        cov_pts_.resize(64);
        for (int i = 0; i < 64; ++i) {
            double t = 2*M_PI*i/64.0;
            double lx = a*std::cos(t)*std::cos(angle)-b*std::sin(t)*std::sin(angle)+cx;
            double lz = a*std::cos(t)*std::sin(angle)+b*std::sin(t)*std::cos(angle)+cz;
            cov_pts_[i] = ChVector<>(lx, 0.05, lz);
        }
    }

    void clearTrails() { true_pts_.clear(); est_pts_.clear(); cov_pts_.clear(); }
    void quit()        { vis_.Quit(); }
    ChVisualSystemIrrlicht& GetVis() { return vis_; }

private:
    ChVisualSystemIrrlicht   vis_;
    RobotEventReceiver        receiver_;
    std::shared_ptr<ChBody>   est_body_;
    std::deque<ChVector<>>    true_pts_;
    std::deque<ChVector<>>    est_pts_;
    std::vector<ChVector<>>   cov_pts_;

    void drawHUD() {
        auto* gui = vis_.GetGUIEnvironment();
        if (!gui) return;
        auto font = gui->getBuiltInFont();
        if (!font) return;

        std::ostringstream ss;
        ss << std::fixed << std::setprecision(2)
           << "T=" << sim_time << "s  RMSE=" << rmse << "m";
        if (paused) ss << "  [PAUSED]";
        std::wstring ws(ss.str().begin(), ss.str().end());

        font->draw(ws.c_str(),
                   irr::core::recti(10,10,700,28),
                   irr::video::SColor(255,200,220,255));
        font->draw(L"W/S:speed  A/D:turn  Q/E:sharp  SPACE:brake  P:pause  R:reset  T:trails  ESC:quit",
                   irr::core::recti(10,28,920,44),
                   irr::video::SColor(200,160,175,195));

        int rw = (int)vis_.GetDevice()->getVideoDriver()->getScreenSize().Width;
        font->draw(L"[BLUE]=true  [ORANGE]=est  [RED]=true trail  [GREEN]=est trail",
                   irr::core::recti(rw-420,10,rw-5,26),
                   irr::video::SColor(220,200,200,200));
    }
};
