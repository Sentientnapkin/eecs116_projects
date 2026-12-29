#!/usr/bin/env python3
"""Adds StartAid.h and its use to a checkout of OpenVINS 6948812:  python3 patch_openvins.py /opt/open_vins"""
import shutil
import sys
from pathlib import Path

HERE, ROOT = Path(__file__).resolve().parent, Path(sys.argv[1])
SRC = ROOT / "ov_init/src"


def change(path, pairs):
    text = path.read_text()
    for old, new in pairs:
        if text.count(old) != 1:
            sys.exit(f"{path.name}: found {text.count(old)} times: {old[:70]}")
        text = text.replace(old, new)
    path.write_text(text)


shutil.copy(HERE / "StartAid.h", SRC / "dynamic/StartAid.h")
change(SRC / "init/InertialInitializer.cpp", [
    ('using namespace ov_init;\n', 'using namespace ov_init;\n#include "dynamic/StartAid.h"\n'),
    ("if (params.init_max_disparity > 0) {", "if (params.init_max_disparity > 0 && !StartAid::get().in_flight) {"),
    ("  if (((has_jerk && wait_for_jerk)", "  if (StartAid::get().in_flight)\n    has_jerk = is_still = false;\n  if (((has_jerk && wait_for_jerk)"),
])
change(SRC / "dynamic/DynamicInitializer.cpp", [
    ('using namespace ov_init;\n', 'using namespace ov_init;\n#include "dynamic/StartAid.h"\n#include <random>\n'),
    ("  const int min_num_meas_to_optimize = (int)params.init_window_time;",
     "  const StartAid &aid = StartAid::get();\n"
     "  const int min_num_meas_to_optimize = aid.in_flight ? 3 : (int)params.init_window_time;"),
    ("(double)(params.init_dyn_num_pose + 1);", "(double)(params.init_dyn_num_pose + 1) * (aid.in_flight ? 0.9 : 1.0);"),
    # --- the paper's scale-less depth: features = (a d + b) * bearing, two unknowns instead of three per feature
    ("  // Make sure we have enough measurements to fully constrain the system\n",
     """  // Scale-less depth of the first image: state is [a, b, velocity, gravity], and only features seen in that image count
  struct Known { Eigen::Vector3d bearing, p_CinI; double d; };
  std::map<size_t, Known> known;
  if (aid.depth) {
    num_measurements = count_valid_features = 0;
    for (auto const &feat : features) {
      if (map_features_num_meas[feat.first] < min_num_meas_to_optimize)
        continue;
      bool found = false;
      int seen = 0;
      for (auto const &camtime : feat.second->timestamps) {
        for (size_t i = 0; i < camtime.second.size(); i++) {
          seen += map_camera_times.count(camtime.second.at(i));
          if (camtime.second.at(i) != oldest_camera_time)
            continue;
          Eigen::Matrix3d R_ItoC = quat_2_Rot(params.camera_extrinsics.at(camtime.first).block(0, 0, 4, 1));
          Eigen::Vector3d p_IinC = params.camera_extrinsics.at(camtime.first).block(4, 0, 3, 1);
          Eigen::Vector3f uv = feat.second->uvs.at(camtime.first).at(i).size() >= 2
              ? Eigen::Vector3f(feat.second->uvs.at(camtime.first).at(i)(0), feat.second->uvs.at(camtime.first).at(i)(1), 1) : Eigen::Vector3f::Zero();
          Eigen::VectorXf un = feat.second->uvs_norm.at(camtime.first).at(i);
          Known k;
          k.bearing = R_ItoC.transpose() * Eigen::Vector3d(un(0), un(1), 1);
          k.p_CinI = -R_ItoC.transpose() * p_IinC;
          if (aid.depth(oldest_camera_time, uv(0), uv(1), k.d)) {
            known[feat.first] = k;
            found = true;
          }
        }
      }
      if (!found) {
        map_features_num_meas[feat.first] = 0;
      } else {
        num_measurements += 2 * seen;
        count_valid_features++;
      }
    }
    if (count_valid_features < min_valid_features)
      return false;
    num_features = count_valid_features;
    system_size = 2 + 3 + 3;
  }
  const int idx_vel = aid.depth ? 2 : size_feature * num_features;

  // Make sure we have enough measurements to fully constrain the system
"""),
    ("  // State ordering is: [features, velocity, gravity]\n  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(num_measurements, system_size);",
     "  // State ordering is: [features, velocity, gravity]\n  std::vector<std::pair<int, int>> row_owner; // (feature, view) of every pair of rows\n"
     "  std::map<double, int> view_index;\n  for (auto const &t : map_camera_times)\n    view_index.insert({t.first, (int)view_index.size()});\n"
     "  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(num_measurements, system_size);"),
    ("        if (size_feature == 1) {\n          assert(false);\n          // Substitute in",
     "        if (aid.depth) {\n          const Known &k = known.at(feat.first);\n          H_i.block(0, 0, 2, 1) = Y * k.d * k.bearing;\n"
     "          H_i.block(0, 1, 2, 1) = Y * k.bearing;\n          b_i -= Y * k.p_CinI;\n        } else if (size_feature == 1) {\n          assert(false);\n          // Substitute in"),
    ("        H_i.block(0, size_feature * num_features + 0, 2, 3) = -DT * Y; ", "        H_i.block(0, idx_vel + 0, 2, 3) = -DT * Y; "),
    ("        H_i.block(0, size_feature * num_features + 3, 2, 3) = 0.5 * DT * DT * Y; ", "        H_i.block(0, idx_vel + 3, 2, 3) = 0.5 * DT * DT * Y; "),
    ("        b.block(index_meas, 0, 2, 1) = b_i;\n", "        b.block(index_meas, 0, 2, 1) = b_i;\n        row_owner.emplace_back(A_index_features.at(feat.first), view_index.at(time));\n"),
    ("  auto rT3 = boost::posix_time::microsec_clock::local_time();\n",
     """  // A known speed at the newest image, in the IMU's axes: R (v0 - g DT + beta) = v. The rows above are in metres, one pixel at 3 m being
  // about 7 mm, so that sets the weight of these three.
  Eigen::Vector3d speed_v = Eigen::Vector3d::Zero(), speed_sigma = Eigen::Vector3d::Ones();
  const bool have_speed = aid.speed && aid.speed(newest_cam_time, speed_v, speed_sigma);
  if (aid.speed && !have_speed)
    return false; // wait for an image that has one
  if (have_speed) {
    auto cpi = map_camera_cpi_I0toIi.at(newest_cam_time);
    const double focal = params.camera_intrinsics.begin()->second->get_value()(0);
    const Eigen::Matrix3d W = (aid.speed_weight * 3.0 * params.sigma_pix / focal * speed_sigma.cwiseInverse()).asDiagonal();
    A.conservativeResize(index_meas + 3, Eigen::NoChange);
    b.conservativeResize(index_meas + 3);
    A.bottomRows(3).setZero();
    A.block(index_meas, idx_vel, 3, 3) = W * cpi->R_k2tau;
    A.block(index_meas, idx_vel + 3, 3, 3) = -cpi->DT * W * cpi->R_k2tau;
    b.tail(3) = W * (speed_v - cpi->R_k2tau * cpi->beta_tau);
  }
  // Algorithm 1 of the paper: 4 features in 3 views, repeated; the paper gives no thresholds; 200 rounds
  if (aid.depth && aid.depth_gate > 0) {
    auto solve = [&](const Eigen::MatrixXd &As, const Eigen::VectorXd &bs, Eigen::VectorXd &x) {
      const Eigen::MatrixXd S1 = As.leftCols(5), S2 = As.rightCols(3);
      const Eigen::MatrixXd inv = (S1.transpose() * S1).ldlt().solve(S1.transpose());
      const Eigen::MatrixXd T = S2.transpose() - S2.transpose() * S1 * inv;
      Eigen::Matrix3d Ds = T * S2;
      Eigen::Vector3d ds = T * bs;
      const double unit = std::cbrt(std::abs(Ds.determinant()));
      Ds /= unit, ds /= unit;
      Eigen::MatrixXd Dd = Ds, dd = ds;
      Eigen::Matrix<double, 7, 1> c = InitializerHelper::compute_dongsi_coeff(Dd, dd, params.gravity_mag);
      Eigen::Matrix<double, 6, 6> M = Eigen::Matrix<double, 6, 6>::Zero();
      M.diagonal(-1).setOnes();
      M.col(5) = -c.reverse().head(6);
      if (!M.allFinite())
        return false;
      Eigen::EigenSolver<Eigen::Matrix<double, 6, 6>> es(M, false);
      double best = INFINITY;
      Eigen::Vector3d g;
      for (int i = 0; i < 6; i++) {
        if (es.eigenvalues()(i).imag() != 0)
          continue;
        const Eigen::Vector3d s = (Ds - es.eigenvalues()(i).real() * Eigen::Matrix3d::Identity()).ldlt().solve(ds);
        const double cost = std::abs(s.norm() - params.gravity_mag);
        if (cost < best)
          best = cost, g = s;
      }
      if (best > 0.1)
        return false;
      x.resize(8);
      x << inv * (bs - S2 * g), g;
      return x.allFinite();
    };
    const double focal = params.camera_intrinsics.begin()->second->get_value()(0);
    std::vector<double> d_of(num_features);
    for (auto const &k : A_index_features)
      d_of[k.second] = known.at(k.first).d;
    const int M = (int)row_owner.size(), views = (int)map_camera_times.size();
    std::mt19937 random(1);
    std::vector<int> best_rows;
    double best_error = INFINITY;
    auto stack = [&](const std::vector<int> &rows, Eigen::MatrixXd &As, Eigen::VectorXd &bs) {
      As.resize(2 * rows.size(), 8), bs.resize(2 * rows.size());
      for (size_t i = 0; i < rows.size(); i++)
        As.middleRows(2 * i, 2) = A.middleRows(2 * rows[i], 2), bs.segment(2 * i, 2) = b.segment(2 * rows[i], 2);
    };
    // error of a sighting in pixels: the row's metres over the feature's depth
    auto pixels = [&](int r, const Eigen::VectorXd &x) {
      const double z = std::max(0.1, x(0) * d_of[row_owner[r].first] + x(1));
      return focal * (A.middleRows(2 * r, 2) * x - b.segment(2 * r, 2)).norm() / z;
    };
    for (int round = 0; round < 200; round++) {
      std::vector<int> f(num_features), v(views - 1), rows;
      std::iota(f.begin(), f.end(), 0), std::iota(v.begin(), v.end(), 1); // the first view says nothing: the bearing comes from it
      std::shuffle(f.begin(), f.end(), random), std::shuffle(v.begin(), v.end(), random);
      for (int r = 0; r < M; r++)
        if (std::count(f.begin(), f.begin() + 4, row_owner[r].first) && std::count(v.begin(), v.begin() + std::min(3, views - 1), row_owner[r].second))
          rows.push_back(r);
      Eigen::MatrixXd As;
      Eigen::VectorXd bs, x;
      if (rows.size() < 5)
        continue;
      stack(rows, As, bs);
      if (!solve(As, bs, x) || x(0) <= 0)
        continue;
      rows.clear();
      for (int r = 0; r < M; r++)
        if (pixels(r, x) < aid.depth_gate)
          rows.push_back(r);
      if ((int)rows.size() < aid.depth_share * M)
        continue;
      stack(rows, As, bs);
      if (!solve(As, bs, x) || x(0) <= 0)
        continue;
      double error = 0;
      for (int r : rows)
        error += std::pow(pixels(r, x), 2) / rows.size();
      if (error < best_error)
        best_error = error, best_rows = rows;
    }
    PRINT_INFO("[init-d]: depth ransac kept %zu of %d\\n", best_rows.size(), M);
    if (!best_rows.empty()) { // otherwise all rows, the paper's version without RANSAC
      Eigen::MatrixXd As;
      Eigen::VectorXd bs;
      stack(best_rows, As, bs);
      A = As, b = bs;
    }
  }
  auto rT3 = boost::posix_time::microsec_clock::local_time();
"""),
    # The gravity (D - l I)^-1 d does not change when D, d and l are scaled together, but with D in its raw units (metres, seconds to the 4th
    # power) the rank test below refuses almost every window of 0.3 s. For every version, version 1 included.
    ("  Eigen::MatrixXd d = Temp * b;\n",
     "  Eigen::MatrixXd d = Temp * b;\n  const double unit = std::cbrt(std::abs(Eigen::Matrix3d(D).determinant()));\n  D /= unit;\n  d /= unit;\n"),
    ("  x_hat.block(0, 0, size_feature * num_features + 3, 1) = state_feat_vel;\n  x_hat.block(size_feature * num_features + 3, 0, 3, 1) = state_grav;\n"
     "  Eigen::Vector3d v_I0inI0 = x_hat.block(size_feature * num_features + 0, 0, 3, 1);",
     "  x_hat.block(0, 0, idx_vel + 3, 1) = state_feat_vel;\n  x_hat.block(idx_vel + 3, 0, 3, 1) = state_grav;\n"
     "  Eigen::Vector3d v_I0inI0 = x_hat.block(idx_vel + 0, 0, 3, 1);"),
    ("  Eigen::Vector3d gravity_inI0 = x_hat.block(size_feature * num_features + 3, 0, 3, 1);", "  Eigen::Vector3d gravity_inI0 = x_hat.block(idx_vel + 3, 0, 3, 1);"),
    ("    if (size_feature == 1) {\n      assert(false);\n      // double depth",
     "    if (aid.depth) {\n      const Known &k = known.at(feat.first);\n      p_FinI0 = (x_hat(0, 0) * k.d + x_hat(1, 0)) * k.bearing + k.p_CinI;\n"
     "    } else if (size_feature == 1) {\n      assert(false);\n      // double depth"),
    ("  // First make sure we have calibration states added\n",
     """  if (have_speed) {
    std::vector<double *> speed_params{ceres_vars_ori.at(map_states.at(newest_cam_time)), ceres_vars_vel.at(map_states.at(newest_cam_time))};
    problem.AddResidualBlock(new Factor_BodySpeed(speed_v, speed_sigma), nullptr, speed_params);
  }

  // First make sure we have calibration states added
"""),
    ("  PRINT_DEBUG(\"[init-d]: %s\\n\", summary.message.c_str());\n",
     """  PRINT_DEBUG("[init-d]: %s\\n", summary.message.c_str());
  if (aid.in_flight) { // for scoring: the poses of the window before and after the refinement (time, position, quaternion as OpenVINS stores it)
    for (auto const &s : map_states) {
      const double *q = ceres_vars_ori[s.second], *p = ceres_vars_pos[s.second], *v = ceres_vars_vel[s.second];
      const Eigen::VectorXd p0 = pos_IiinG.at(s.first), q0 = ori_GtoIi.at(s.first), v0 = vel_IiinG.at(s.first);
      fprintf(stderr, "WINDOW %.9f %.6f %.6f %.6f %.7f %.7f %.7f %.7f %.6f %.6f %.6f %.6f %.6f %.6f %.7f %.7f %.7f %.7f %.6f %.6f %.6f\\n", s.first, p[0], p[1], p[2],
              q[0], q[1], q[2], q[3], v[0], v[1], v[2], p0(0), p0(1), p0(2), q0(0), q0(1), q0(2), q0(3), v0(0), v0(1), v0(2));
    }
  }
"""),
])
print("patched", ROOT)
