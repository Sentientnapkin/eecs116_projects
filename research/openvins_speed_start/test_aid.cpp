// Checks the hand-written derivative of Factor_BodySpeed against finite differences, in OpenVINS's error convention (JPL, left).
#include "StartAid.h"
#include <cstdio>
int main() {
  srand(3);
  const Eigen::Vector4d q = Eigen::Vector4d::Random().normalized();
  const Eigen::Vector3d v(1.2, -.4, .7);
  ov_init::Factor_BodySpeed f(Eigen::Vector3d(.1, .2, .3), Eigen::Vector3d(.3, .5, 1));
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> Jq;
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> Jv;
  double *J[] = {Jq.data(), Jv.data()};
  Eigen::Vector3d r, s;
  const double *p[] = {q.data(), v.data()};
  f.Evaluate(p, r.data(), J);
  double worst = 0;
  for (int k = 0; k < 3; k++) {
    const double h = 1e-6;
    Eigen::Vector4d dq(0, 0, 0, 1);
    dq(k) = h / 2;
    const Eigen::Vector4d q2 = ov_core::quat_multiply(dq, q);
    Eigen::Vector3d v2 = v;
    v2(k) += h;
    const double *pq[] = {q2.data(), v.data()}, *pv[] = {q.data(), v2.data()};
    f.Evaluate(pq, s.data(), nullptr);
    worst = std::max(worst, ((s - r) / h - Jq.col(k)).norm());
    f.Evaluate(pv, s.data(), nullptr);
    worst = std::max(worst, ((s - r) / h - Jv.col(k)).norm());
  }
  std::printf("largest difference %.1e\n", worst);
  return worst > 1e-4;
}
