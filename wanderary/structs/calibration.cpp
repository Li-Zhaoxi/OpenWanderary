
#include "wanderary/structs/calibration.h"

#include <vector>

namespace wdr {

Eigen::Matrix4d SensorParameters::AsTransMat() const {
  Eigen::Matrix4d res = Eigen::Matrix4d::Identity();
  res.block<3, 3>(0, 0) = quat_.toRotationMatrix();
  res.block<3, 1>(0, 3) = loc_;
  return res;
}

void LidarParameters::EstimateBeamInclinations(
    int rows, std::vector<double>* beam_inclinations) const {
  const double diff = beam_inclination_max_ - beam_inclination_min_;
  beam_inclinations->resize(rows);
  for (int i = 0; i < rows; i++)
    (*beam_inclinations)[i] = (0.5 + i) / rows * diff + beam_inclination_min_;
}

}  // namespace wdr
