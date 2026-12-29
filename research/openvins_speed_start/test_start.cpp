// The start on made-up data whose answer is known: a camera flies past random points and turns.
//   test_start              without noise every version must return the true speed
//   test_start <pixels> <window s>   with noise: median speed error of each version over 40 scenes, after the closed form and after the refinement
#include <cstdio>
#include <random>

#include "dynamic/DynamicInitializer.h"
#include "dynamic/StartAid.h"
#include "feat/FeatureDatabase.h"
#include "types/IMU.h"
#include "types/Landmark.h"
#include "types/PoseJPL.h"
#include "utils/print.h"
#include "utils/sensor_data.h"

using Eigen::Matrix3d;
using Eigen::Vector3d;

double median(std::vector<double> x) { return x.empty() ? NAN : (std::sort(x.begin(), x.end()), x[x.size() / 2]); }

int main(int argc, char **argv) {
  const double noise = argc > 1 ? std::stod(argv[1]) : 0, window = argc > 2 ? std::stod(argv[2]) : 0.5;
  ov_core::Printer::setPrintLevel("ERROR");
  ov_init::InertialInitializerOptions o;
  o.init_window_time = window + .001, o.init_dyn_num_pose = 5, o.init_max_features = 50, o.init_dyn_min_deg = 0, o.init_dyn_mle_max_threads = 1;
  o.init_dyn_mle_max_time = 60, o.init_dyn_mle_max_iter = 300, o.sigma_pix = 1;
  Eigen::VectorXd K(8);
  K << 229, 229, 188, 120, 0, 0, 0, 0;
  auto cam = std::make_shared<ov_core::CamRadtan>(376, 240);
  cam->set_value(K);
  Matrix3d R_ItoC;
  R_ItoC << 0, -1, 0, 1, 0, 0, 0, 0, 1; // camera looks along the IMU's z, like EuRoC
  const Vector3d p_IinC(.02, .05, -.01);
  Eigen::VectorXd ext(7);
  ext << ov_core::rot_2_quat(R_ItoC), p_IinC;
  o.camera_intrinsics[0] = cam, o.camera_extrinsics[0] = ext;
  auto &aid = ov_init::StartAid::get();
  aid.in_flight = true;
  bool fine = true;
  for (const std::string version : {"own", "zero", "noisy", "exact", "depth"}) {
    std::vector<double> error;
    int failed = 0;
    for (int seed = 0; seed < (noise > 0 ? 40 : 5); seed++) {
      std::mt19937 random(seed);
      std::normal_distribution<double> n;
      std::uniform_real_distribution<double> u(-1, 1);
      const Vector3d v0(u(random), u(random), u(random)), a(u(random), 2 * u(random), u(random)), w(.5 * u(random), .5 * u(random), .5 * u(random));
      Matrix3d R0; // world to IMU: z of the IMU horizontal
      R0 << 0, 0, 1, 0, 1, 0, -1, 0, 0;
      // world z is up; velocity v0 + a sin(3 t) / 3
      auto R = [&](double t) -> Matrix3d { return ov_core::exp_so3(-w * t) * R0; };
      auto p = [&](double t) -> Vector3d { return v0 * t + a * (1 - std::cos(3 * t)) / 9; };
      auto v = [&](double t) -> Vector3d { return v0 + a * std::sin(3 * t) / 3; };
      auto imu = std::make_shared<std::vector<ov_core::ImuData>>();
      for (int i = 0; i <= 1000 * (window + .2); i++) {
        ov_core::ImuData d;
        const double t = i * 1e-3;
        d.timestamp = 1 + t, d.wm = w, d.am = R(t) * (a * std::cos(3 * t) + Vector3d(0, 0, 9.81));
        imu->push_back(d);
      }
      auto db = std::make_shared<ov_core::FeatureDatabase>();
      const double first = .05, last = first + window;
      std::map<std::pair<int, int>, double> depth_at;
      for (int f = 0; f < 60; f++) {
        const Matrix3d C = R_ItoC * R(first);
        const double z = 3 + 1.5 * u(random);
        const Vector3d world = p(first) + C.transpose() * (Vector3d(.55 * u(random), .35 * u(random), 1) * z - p_IinC);
        for (double t = first; t < last + 1e-6; t += .05) {
          const Vector3d c = R_ItoC * R(t) * (world - p(t)) + p_IinC;
          const double x = c(0) / c(2) + noise * n(random) / 229, y = c(1) / c(2) + noise * n(random) / 229;
          const float px = 229 * x + 188, py = 229 * y + 120;
          db->update_feature(f, 1 + t, 0, px, py, x, y);
          if (t == first)
            depth_at[{(int)std::lround(double(px) * 100), (int)std::lround(double(py) * 100)}] = (z - .7) / 2.5; // true depth = 2.5 d + 0.7
        }
      }
      const Vector3d truth = R(last) * v(last);
      aid.speed = nullptr, aid.depth = nullptr;
      if (version == "depth")
        aid.depth = [&](double, double x, double y, double &d) { return d = depth_at.at({(int)std::lround(x * 100), (int)std::lround(y * 100)}), true; };
      else if (version != "own")
        aid.speed = [&](double, Vector3d &out, Vector3d &sigma) {
          sigma.setConstant(version == "zero" ? 1 : version == "noisy" ? .3 : .02);
          out = version == "zero" ? Vector3d(0, 0, 0) : version == "noisy" ? Vector3d(truth + .3 * Vector3d(n(random), n(random), n(random))) : truth;
          return true;
        };
      ov_init::DynamicInitializer init(o, db, imu);
      double time;
      Eigen::MatrixXd cov;
      std::vector<std::shared_ptr<ov_type::Type>> order;
      std::shared_ptr<ov_type::IMU> state;
      std::map<double, std::shared_ptr<ov_type::PoseJPL>> clones;
      std::unordered_map<size_t, std::shared_ptr<ov_type::Landmark>> points;
      if (!init.initialize(time, cov, order, state, clones, points)) {
        failed++;
        continue;
      }
      error.push_back((state->Rot() * state->vel() - truth).norm());
    }
    std::printf("%-6s speed error %.4f m/s, %d failed\n", version.c_str(), median(error), failed);
    if (noise == 0 && (version == "own" || version == "exact" || version == "depth"))
      fine &= failed == 0 && median(error) < .02;
  }
  return !fine;
}
