// What a start in mid-flight may be told besides images and IMU. Everything is off unless an estimator sets it.
#ifndef OV_INIT_STARTAID_H
#define OV_INIT_STARTAID_H
#include <Eigen/Eigen>
#include <ceres/ceres.h>
#include <functional>
#include <vector>

#include "utils/quat_ops.h"

namespace ov_init {

struct StartAid {
  // For windows below 1 s and a drone that is known to fly: always the dynamic start, at least 3 sightings per feature, images picked with 10 % slack
  bool in_flight = false;
  // Velocity of the IMU in its own axes at this image time, and its standard deviation per axis. False: none for this image.
  std::function<bool(double time, Eigen::Vector3d &v, Eigen::Vector3d &sigma)> speed;
  double speed_weight = 1; // of the speed in the closed-form step, on top of its sigma
  // Scale-less depth (Merrill et al., RSS 2023, eq. 26) at a raw pixel of the image taken at this time. False: none.
  std::function<bool(double time, double u, double v, double &depth)> depth;
  double depth_gate = 3, depth_share = 0.6; // RANSAC: largest error in pixels, smallest share of sightings that agree; gate 0 is no RANSAC
  static StartAid &get() {
    static StartAid aid;
    return aid;
  }
};

// Residual (R_GtoI * v_IinG - measured) / sigma
class Factor_BodySpeed : public ceres::SizedCostFunction<3, 4, 3> {
public:
  Factor_BodySpeed(const Eigen::Vector3d &v, const Eigen::Vector3d &sigma) : v_(v), w_(sigma.cwiseInverse()) {}
  bool Evaluate(double const *const *p, double *residuals, double **J) const override {
    const Eigen::Matrix3d R = ov_core::quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(p[0]));
    const Eigen::Vector3d body = R * Eigen::Map<const Eigen::Vector3d>(p[1]);
    Eigen::Map<Eigen::Vector3d> r(residuals);
    r = w_.asDiagonal() * (body - v_);
    if (J && J[0]) {  // local error on the left, JPL: R = (I - [theta]x) R; the 4th column is unused, as in OpenVINS's own factors
      Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> H(J[0]);
      H.setZero();
      H.leftCols<3>() = w_.asDiagonal() * ov_core::skew_x(body);
    }
    if (J && J[1]) {
      Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> H(J[1]);
      H = w_.asDiagonal() * R;
    }
    return true;
  }

private:
  Eigen::Vector3d v_, w_;
};

} // namespace ov_init
#endif
