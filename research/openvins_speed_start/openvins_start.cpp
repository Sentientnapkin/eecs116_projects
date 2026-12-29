// OpenVINS started in mid-flight, with or without something that tells it its speed or the shape of the scene. Settings come from the environment:
//   START_WINDOW   seconds of the start-up window                    START_SPEEDS  table "t_ns,vx,vy,vz,sx,sy,sz": IMU velocity in its own axes, and sigma
//   START_ITERATIONS  most rounds of the refinement, 50 in OpenVINS
//   START_FEATURES  a start needs 3/4 of this many points              START_WEIGHT  of the speed in the closed-form step
//   START_INFLATE   factor on the variance of speed and accelerometer bias after the start, 100 in OpenVINS
//   START_GATE      "pixels,share" of the RANSAC with depth
//   START_SIGMA     factor on the speed's sigma, in both steps
//   START_BIAS     "gx,gy,gz,ax,ay,az", the assumed IMU biases       START_DEPTH   folder with <t_ns>.png, 16 bit, MiDaS inverse depth of whole images
// Everything else is openvins.cpp of VIO_research with 75 features at the start and 5 poses, as in Merrill et al. (RSS 2023).
#include "estimator.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "dynamic/StartAid.h"
#include "state/State.h"

namespace {

std::string setting(const char *name) { return std::getenv(name) ? std::getenv(name) : ""; }

std::vector<double> numbers(const std::string &line) {
  std::vector<double> out;
  std::stringstream s(line);
  for (std::string cell; std::getline(s, cell, ',');)
    out.push_back(std::stod(cell));
  return out;
}

int64_t first_stamp(const std::string &flight) { // the bench counts seconds from here
  std::ifstream f(flight + "/imu0/data.csv");
  for (std::string line; std::getline(f, line);)
    if (!line.empty() && line[0] != '#')
      return std::stoll(line);
  throw std::runtime_error("no IMU data");
}

class Start : public Estimator {
public:
  explicit Start(const Camera &camera) : t0(first_stamp(setting("BENCH_FLIGHT"))) {
    auto parser = std::make_shared<ov_core::YamlParser>("/opt/open_vins/config/euroc_mav/estimator_config.yaml");
    ov_core::Printer::setPrintLevel(std::getenv("START_TALK") ? "ALL" : "WARNING");
    ov_msckf::VioManagerOptions options;
    options.print_and_load(parser);
    if (!parser->successful() || options.state_options.num_cameras != 1)
      throw std::runtime_error("OpenVINS configuration did not load as monocular");
    options.num_opencv_threads = 0;
    auto &init = options.init_options;
    init.init_dyn_use = true;
    init.init_window_time = std::stod(setting("START_WINDOW"));
    init.init_dyn_num_pose = 5;
    init.init_max_features = 75;
    init.init_dyn_min_deg = 0;       // their 10 degrees are for a window of 2 s
    init.init_dyn_mle_max_time = 60; // not the wall clock but the 50 iterations end it, so the result does not depend on the computer
    init.init_dyn_mle_max_threads = 1;
    if (!setting("START_INFLATE").empty()) // OpenVINS distrusts the speed and the accelerometer bias of a start by a factor of 100
      init.init_dyn_inflation_velocity = init.init_dyn_inflation_bias_accel = std::stod(setting("START_INFLATE"));
    if (!setting("START_FEATURES").empty())
      init.init_max_features = std::stoi(setting("START_FEATURES"));
    if (!setting("START_ITERATIONS").empty())
      init.init_dyn_mle_max_iter = std::stoi(setting("START_ITERATIONS"));
    if (!setting("START_BIAS").empty()) {
      const auto b = numbers(setting("START_BIAS"));
      init.init_dyn_bias_g << b.at(0), b.at(1), b.at(2);
      init.init_dyn_bias_a << b.at(3), b.at(4), b.at(5);
    }
    auto &aid = ov_init::StartAid::get();
    aid.in_flight = true;
    if (!setting("START_WEIGHT").empty())
      aid.speed_weight = std::stod(setting("START_WEIGHT"));
    if (!setting("START_SPEEDS").empty()) {
      std::ifstream f(setting("START_SPEEDS"));
      for (std::string line; std::getline(f, line);)
        speeds[std::stoll(line)] = numbers(line.substr(line.find(',') + 1));
      if (speeds.empty())
        throw std::runtime_error("no speeds");
      aid.speed = [this](double t, Eigen::Vector3d &v, Eigen::Vector3d &sigma) {
        const auto s = nearest(speeds, t);
        if (s == speeds.end())
          return false;
        v << s->second[0], s->second[1], s->second[2];
        sigma << s->second[3], s->second[4], s->second[5];
        if (!setting("START_SIGMA").empty())
          sigma *= std::stod(setting("START_SIGMA"));
        return true;
      };
    }
    if (!setting("START_GATE").empty()) {
      aid.depth_gate = numbers(setting("START_GATE")).at(0);
      aid.depth_share = numbers(setting("START_GATE")).at(1);
    }
    if (!setting("START_DEPTH").empty())
      aid.depth = [this, camera](double t, double u, double v, double &d) {
        const int64_t ns = t0 + std::llround(t * 1e9);
        if (ns / 1000 != depth_ns / 1000) {
          depth_ns = ns;
          const cv::Mat raw = cv::imread(setting("START_DEPTH") + "/" + std::to_string(ns / 1000) + ".png", cv::IMREAD_UNCHANGED);
          depth.release();
          if (!raw.empty()) {
            raw.convertTo(depth, CV_32F);
            cv::normalize(depth, depth, 1, 2, cv::NORM_MINMAX); // eq. 26
          }
        }
        if (depth.empty()) { // more than 3 s after the first image: too late to count as a quick start
          std::cerr << "no depth for image " << ns << "\n";
          return false;
        }
        cv::Mat at;
        cv::getRectSubPix(depth, {1, 1}, cv::Point2f((u + 0.5) * depth.cols / camera.width - 0.5, (v + 0.5) * depth.rows / camera.height - 0.5), at);
        d = 1 / at.at<float>(0, 0);
        return true;
      };

    Eigen::VectorXd intrinsics(8);
    intrinsics << camera.fx, camera.fy, camera.cx, camera.cy, camera.k1, camera.k2, camera.p1, camera.p2;
    auto model = std::make_shared<ov_core::CamRadtan>(camera.width, camera.height);
    model->set_value(intrinsics);
    const Eigen::Matrix4d T = Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>>(camera.T_imu_cam);
    const Eigen::Matrix3d R_imu_to_cam = T.topLeftCorner<3, 3>().transpose();
    Eigen::VectorXd extrinsics(7);
    extrinsics << ov_core::rot_2_quat(R_imu_to_cam), -R_imu_to_cam * T.topRightCorner<3, 1>();
    options.camera_intrinsics[0] = init.camera_intrinsics[0] = model;
    options.camera_extrinsics[0] = init.camera_extrinsics[0] = extrinsics;
    vio = std::make_unique<ov_msckf::VioManager>(options);
  }

  void imu(const Imu &s) override {
    ov_core::ImuData m;
    m.timestamp = s.t;
    m.wm << s.gyro[0], s.gyro[1], s.gyro[2];
    m.am << s.accel[0], s.accel[1], s.accel[2];
    vio->feed_measurement_imu(m);
  }

  bool image(const Image &image, Pose &pose) override {
    ov_core::CameraData m;
    m.timestamp = image.t;
    m.sensor_ids = {0};
    m.images = {cv::Mat(image.height, image.width, CV_8UC1, const_cast<uint8_t *>(image.data)).clone()};
    m.masks = {cv::Mat::zeros(image.height, image.width, CV_8UC1)};
    vio->feed_measurement_camera(m);
    // initialized() waits for the first camera update, 5 images after the start; the state exists as soon as the start succeeds
    const auto state = vio->get_state();
    if (state->_timestamp <= 0)
      return false;
    pose.t = state->_timestamp + state->_calib_dt_CAMtoIMU->value()(0);
    Eigen::Map<Eigen::Vector3d>(pose.p) = state->_imu->pos();
    Eigen::Map<Eigen::Vector4d>(pose.q) = state->_imu->quat();
    Eigen::Map<Eigen::Vector3d>(pose.v) = state->_imu->Rot() * state->_imu->vel();
    return true;
  }

private:
  using Table = std::map<int64_t, std::vector<double>>;
  Table::const_iterator nearest(const Table &table, double t) const {
    const int64_t ns = t0 + std::llround(t * 1e9);
    const auto it = table.lower_bound(ns - 1000); // seconds as double are exact to well below 1 us
    return it != table.end() && it->first <= ns + 1000 ? it : table.end();
  }
  int64_t t0, depth_ns = -1;
  Table speeds;
  cv::Mat depth;
  std::unique_ptr<ov_msckf::VioManager> vio;
};

} // namespace

std::unique_ptr<Estimator> make_estimator(const Camera &camera) { return std::make_unique<Start>(camera); }
