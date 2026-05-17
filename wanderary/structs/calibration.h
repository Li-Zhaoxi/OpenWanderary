#pragma once

#include <map>
#include <memory>
#include <vector>

#include <wanderary/structs/enums.h>

#include <Eigen/Dense>

namespace wdr {

class SensorParameters {
 public:
  SensorParameters(SensorNameID sensor_id, const Eigen::Vector3d &loc,
                   const Eigen::Quaterniond &quat)
      : id_(sensor_id), loc_(loc), quat_(quat) {}
  SensorParameters(SensorNameID id, const Eigen::Matrix4d &transmat)
      : id_(id),
        loc_(transmat.block<3, 1>(0, 3)),
        quat_(Eigen::Quaterniond(transmat.block<3, 3>(0, 0))) {}
  virtual ~SensorParameters() = default;
  SensorNameID sensor_id() const { return id_; }
  Eigen::Matrix4d AsTransMat() const;

 private:
  const SensorNameID id_ = SensorNameID::kUnknown;
  const Eigen::Vector3d loc_;
  const Eigen::Quaterniond quat_;
};

class LidarParameters : public SensorParameters {
 public:
  LidarParameters(SensorNameID id, const Eigen::Vector3d &loc,
                  const Eigen::Quaterniond &quat,
                  const std::vector<double> &beam_inclinations, double beam_min,
                  double beam_max)
      : SensorParameters(id, loc, quat),
        beam_inclinations_(beam_inclinations),
        beam_inclination_min_(beam_min),
        beam_inclination_max_(beam_max) {}
  LidarParameters(SensorNameID id, const Eigen::Matrix4d &transmat,
                  const std::vector<double> &beam_inclinations, double beam_min,
                  double beam_max)
      : SensorParameters(id, transmat),
        beam_inclinations_(beam_inclinations),
        beam_inclination_min_(beam_min),
        beam_inclination_max_(beam_max) {}
  ~LidarParameters() override = default;

  double beam_inclination_min() const { return beam_inclination_min_; }
  double beam_inclination_max() const { return beam_inclination_max_; }
  void EstimateBeamInclinations(int rows,
                                std::vector<double> *beam_inclinations) const;
  void UpdateBeamInclinations(int rows) {
    EstimateBeamInclinations(rows, &beam_inclinations_);
  }
  const std::vector<double> &beam_inclinations() const {
    return beam_inclinations_;
  }

 private:
  std::vector<double> beam_inclinations_;
  const double beam_inclination_min_ = 0.0;
  const double beam_inclination_max_ = 0.0;
};

class CalibrationManager final {
 public:
  CalibrationManager() = default;

  void AddSensor(const std::shared_ptr<SensorParameters> &params) {
    const auto sensor_id = params->sensor_id();
    if (sensor_params_.find(sensor_id) == sensor_params_.end()) {
      sensor_params_[sensor_id] = params;
    } else {
      LOG(FATAL) << "Current manager already has a sensor with id "
                 << SensorNameID2str(sensor_id);
    }
  }

  template <typename T>
  const T *GetSensorParms(SensorNameID sensor_id) const;

 private:
  std::map<SensorNameID, std::shared_ptr<SensorParameters>> sensor_params_;
};

}  // namespace wdr

#include <wanderary/structs/impl/calibration.hpp>
