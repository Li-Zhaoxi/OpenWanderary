#include <Eigen/Dense>

namespace wdr {

class Pose {
 public:
  Pose() : Pose(0, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()) {}
  Pose(int64_t timestamp, const Eigen::Vector3d &loc,
       const Eigen::Vector3d &rpy);

  Eigen::Matrix4d AsMat() const;

 private:
  int64_t timestamp_;
  Eigen::Vector3d position_;
  Eigen::Quaterniond orientation_;
};

}  // namespace wdr
