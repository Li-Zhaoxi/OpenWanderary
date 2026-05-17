
#include "wanderary/structs/pose.h"

namespace wdr {

Pose::Pose(int64_t timestamp, const Eigen::Vector3d &loc,
           const Eigen::Vector3d &rpy)
    : timestamp_(timestamp), position_(loc) {
  // rpy转四元数
  orientation_ = Eigen::AngleAxisd(rpy[0], Eigen::Vector3d::UnitX()) *
                 Eigen::AngleAxisd(rpy[1], Eigen::Vector3d::UnitY()) *
                 Eigen::AngleAxisd(rpy[2], Eigen::Vector3d::UnitZ());
  orientation_.normalize();
}

Eigen::Matrix4d Pose::AsMat() const {
  Eigen::Matrix4d res = Eigen::Matrix4d::Identity();
  res.block<3, 3>(0, 0) = orientation_.toRotationMatrix();
  res.block<3, 1>(0, 3) = position_;
  return res;
}

}  // namespace wdr
