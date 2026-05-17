#include "wanderary/io/msg_convertor/open_waymo_dataset.h"

#include <map>
#include <memory>
#include <utility>
#include <vector>

#include <glog/logging.h>

#include "wanderary/structs/pose.h"
#include "wanderary/utils/common_utils.h"

namespace wdr::msg {

namespace {

using WaymoCameraID = waymo::open_dataset::CameraName_Name;
using WaymoLaserID = waymo::open_dataset::LaserName_Name;

template <typename T>
using RepeatedPtrField = google::protobuf::RepeatedPtrField<T>;

SensorNameID ConvertCameraNameToWdrID(WaymoCameraID name) {
  SensorNameID res = SensorNameID::kUnknown;

  switch (name) {
    case WaymoCameraID::CameraName_Name_UNKNOWN:
      res = SensorNameID::kUnknown;
      break;
    case WaymoCameraID::CameraName_Name_FRONT:
      res = SensorNameID::kCameraFront;
      break;
    case WaymoCameraID::CameraName_Name_FRONT_LEFT:
      res = SensorNameID::kCameraFrontLeft;
      break;
    case WaymoCameraID::CameraName_Name_FRONT_RIGHT:
      res = SensorNameID::kCameraFrontRight;
      break;
    case WaymoCameraID::CameraName_Name_SIDE_LEFT:
      res = SensorNameID::kCameraSideLeft;
      break;
    case WaymoCameraID::CameraName_Name_SIDE_RIGHT:
      res = SensorNameID::kCameraSideRight;
      break;
    case WaymoCameraID::CameraName_Name_REAR_LEFT:
      res = SensorNameID::kCameraRearLeft;
      break;
    case WaymoCameraID::CameraName_Name_REAR:
      res = SensorNameID::kCameraRear;
      break;
    case WaymoCameraID::CameraName_Name_REAR_RIGHT:
      res = SensorNameID::kCameraRearRight;
      break;
    default:
      LOG(FATAL) << "Unknown sensor name: " << name;
      break;
  }

  return res;
}

SensorNameID ConvertLaserNameToSensorNameID(const WaymoLaserID &name) {
  SensorNameID res = SensorNameID::kUnknown;

  switch (name) {
    case WaymoLaserID::LaserName_Name_UNKNOWN:
      res = SensorNameID::kUnknown;
      break;
    case WaymoLaserID::LaserName_Name_TOP:
      res = SensorNameID::kLaserTop;
      break;
    case WaymoLaserID::LaserName_Name_FRONT:
      res = SensorNameID::kLaserFront;
      break;
    case WaymoLaserID::LaserName_Name_SIDE_LEFT:
      res = SensorNameID::kLaserSideLeft;
      break;
    case WaymoLaserID::LaserName_Name_SIDE_RIGHT:
      res = SensorNameID::kLaserSideRight;
      break;
    case WaymoLaserID::LaserName_Name_REAR:
      res = SensorNameID::kLaserRear;
      break;
    default:
      LOG(FATAL) << "Unknown sensor name: " << name;
      break;
  }
  return res;
}

struct WaymoLaserData {
  waymo::open_dataset::MatrixFloat range_image;
  waymo::open_dataset::MatrixFloat camera_projection;
  waymo::open_dataset::MatrixFloat seg_label;
};

void ParseRangeImageAndCameraProjection(
    const RepeatedPtrField<waymo::open_dataset::Laser> &lasers,
    std::map<SensorNameID, std::vector<WaymoLaserData>> *laser_datas,
    waymo::open_dataset::MatrixFloat *range_image_top_pose) {
  for (const auto &laser : lasers) {
    const auto &ri_return1 = laser.ri_return1();
    const auto &ri_return2 = laser.ri_return2();
    const auto laser_name = laser.name();
    const auto sensor_id = ConvertLaserNameToSensorNameID(laser_name);
    if (laser_datas->find(sensor_id) == laser_datas->end())
      laser_datas->insert(
          std::make_pair(sensor_id, std::vector<WaymoLaserData>()));

    std::vector<unsigned char> decompressed;
    if (ri_return1.has_range_image_compressed()) {
      WaymoLaserData tmp;
      wdr::DecodeCompressedData(ri_return1.range_image_compressed(),
                                CompressType::kZLIB, &decompressed);
      tmp.range_image.ParseFromArray(decompressed.data(), decompressed.size());

      if (laser_name == waymo::open_dataset::LaserName_Name_TOP) {
        wdr::DecodeCompressedData(ri_return1.range_image_pose_compressed(),
                                  CompressType::kZLIB, &decompressed);
        range_image_top_pose->ParseFromArray(decompressed.data(),
                                             decompressed.size());
      }

      wdr::DecodeCompressedData(ri_return1.camera_projection_compressed(),
                                CompressType::kZLIB, &decompressed);
      tmp.camera_projection.ParseFromArray(decompressed.data(),
                                           decompressed.size());

      if (ri_return1.has_segmentation_label_compressed()) {
        wdr::DecodeCompressedData(ri_return1.segmentation_label_compressed(),
                                  CompressType::kZLIB, &decompressed);
        tmp.seg_label.ParseFromArray(decompressed.data(), decompressed.size());
      }
      laser_datas->at(sensor_id).push_back(std::move(tmp));
    }

    if (ri_return2.has_range_image_compressed()) {
      WaymoLaserData tmp;
      wdr::DecodeCompressedData(ri_return2.range_image_compressed(),
                                CompressType::kZLIB, &decompressed);
      tmp.range_image.ParseFromArray(decompressed.data(), decompressed.size());

      wdr::DecodeCompressedData(ri_return2.camera_projection_compressed(),
                                CompressType::kZLIB, &decompressed);
      tmp.camera_projection.ParseFromArray(decompressed.data(),
                                           decompressed.size());

      if (ri_return2.has_segmentation_label_compressed()) {
        wdr::DecodeCompressedData(ri_return2.segmentation_label_compressed(),
                                  CompressType::kZLIB, &decompressed);
        tmp.seg_label.ParseFromArray(decompressed.data(), decompressed.size());
      }
      laser_datas->at(sensor_id).push_back(std::move(tmp));
    }
  }
}

/**
 * \brief 构建Lidar矩阵Pose
 * \param[in] range_image_top_pose, [H, W, 6]矩阵, xyzrpy
 * \param[out] poses, [H, W]矩阵, 每个元素为Pose
 */
void ConstructPoseMatrix(
    const waymo::open_dataset::MatrixFloat &range_image_top_pose,
    std::vector<std::vector<wdr::Pose>> *poses) {
  const auto &shape = range_image_top_pose.shape();
  CHECK_EQ(shape.dims_size(), 3);
  const int rows = shape.dims(0);
  const int cols = shape.dims(1);
  const int channels = shape.dims(2);
  CHECK_EQ(channels, 6);

  poses->resize(rows);
  const float *data = range_image_top_pose.data().data();
  for (int i = 0; i < rows; i++) {
    const int idx = i * cols * channels;
    const float *row_data = data + idx;
    auto &row_poses = poses->at(i);
    row_poses.resize(cols);
    for (int j = 0; j < cols; j++) {
      const float *pose_data = row_data + j * channels;
      const Eigen::Vector3d loc_(pose_data[3], pose_data[4], pose_data[5]);
      const Eigen::Vector3d rpy_(pose_data[0], pose_data[1], pose_data[2]);
      row_poses[j] = wdr::Pose(0, loc_, rpy_);
    }
  }
}

/**
 * \brief 将RangeImages转换为点云
 * \param[in] manager 标定器
 * \param[in] range_image_top_pose, [H, W, 6]矩阵
 */
void ConvertRangeImage2PointCloud(
    const CalibrationManager &manager, const Pose &frame_pose,
    const waymo::open_dataset::MatrixFloat &range_image_top_pose,
    const std::map<SensorNameID, std::vector<WaymoLaserData>> &laser_map,
    int ri_index) {
  const Eigen::Matrix4d Tw2v = frame_pose.AsMat().inverse();
  std::vector<std::vector<wdr::Pose>> poses;
  ConstructPoseMatrix(range_image_top_pose, &poses);

  for (const auto &[sensor_id, laser_data] : laser_map) {
    // 获取对应传感器标定器
    const auto calib = manager.GetSensorParms<LidarParameters>(sensor_id);

    CHECK_GT(laser_data.size(), ri_index);
    const auto &range_image = laser_data[ri_index].range_image;
    CHECK_EQ(range_image.shape().dims_size(), 3);
    const int range_h = range_image.shape().dims(0);
    const int range_w = range_image.shape().dims(1);
    const int val_dim = range_image.shape().dims(2);
    CHECK_EQ(val_dim, 4);

    std::vector<double> beam_inclinations;
    if (calib->beam_inclinations().size() > 0)
      beam_inclinations = calib->beam_inclinations();
    else
      calib->EstimateBeamInclinations(range_image.shape().dims(0),
                                      &beam_inclinations);
    const int mid_idx = beam_inclinations.size() / 2;
    const int bead_num = beam_inclinations.size();
    for (int i = 0; i < mid_idx; i++)
      std::swap(beam_inclinations[i], beam_inclinations[bead_num - 1 - i]);

    // 坐标系相关
    const Eigen::Matrix4d extrinsic = calib->AsTransMat();
    const double az_correction = std::atan2(extrinsic(1, 0), extrinsic(0, 0));
    std::vector<double> azimuths(range_w, 0);
    for (int k = 0; k < range_w; k++) {
      const double ratio = (static_cast<double>(range_w - k) - 0.5) /
                           static_cast<double>(range_w);
      azimuths[k] = (ratio * 2. - 1.) * M_PI - az_correction;
    }

    const bool flag_pose_local = sensor_id == SensorNameID::kLaserTop;

    const float *image_data = range_image.data().data();

    for (int idxh = 0; idxh < range_h; idxh++) {
      int idxst = idxh * range_w * val_dim;
      for (int idxw = 0; idxw < range_w; idxw++) {
        const float *ptr = image_data + idxst + idxw * val_dim;
        if (ptr[0] <= 0) continue;

        const double azimuth = azimuths[idxw];
        const double inclination = beam_inclinations[idxh];
        const double cos_azimuth = std::cos(azimuth);
        const double sin_azimuth = std::sin(azimuth);
        const double cos_incl = std::cos(inclination);
        const double sin_incl = std::sin(inclination);

        const double x = cos_azimuth * cos_incl * ptr[0];
        const double y = sin_azimuth * cos_incl * ptr[0];
        const double z = sin_incl * ptr[0];
        Eigen::Vector4d image_cartesian =
            extrinsic * Eigen::Vector4d(x, y, z, 1.0);
        if (flag_pose_local) {
          const Eigen::Matrix4d Tp2v = Tw2v * poses[idxh][idxw].AsMat();
          image_cartesian = Tp2v * image_cartesian;
        }
      }
    }
  }
}

}  // namespace

void ConvertTransformMsgToMatrix4d(const waymo::open_dataset::Transform &msg,
                                   Eigen::Matrix4d *matrix) {
  CHECK_EQ(msg.transform_size(), 16);
  for (int i = 0; i < 16; ++i) (*matrix)(i / 4, i % 4) = msg.transform(i);
}

LidarParameters ConvertLidarParmsMsgToCalibration(
    const waymo::open_dataset::LaserCalibration &msg) {
  const auto sensor_id = ConvertLaserNameToSensorNameID(msg.name());

  const int beam_num = msg.beam_inclinations_size();
  std::vector<double> beam_inclinations(beam_num);
  for (int i = 0; i < beam_num; ++i)
    beam_inclinations[i] = msg.beam_inclinations(i);

  Eigen::Matrix4d transmat;
  ConvertTransformMsgToMatrix4d(msg.extrinsic(), &transmat);

  return LidarParameters(sensor_id, transmat, beam_inclinations,
                         msg.beam_inclination_min(),
                         msg.beam_inclination_max());
}

void ConvertCalibrationManager(const waymo::open_dataset::Context &msg,
                               CalibrationManager *manager) {
  const int laser_num = msg.laser_calibrations_size();
  for (int i = 0; i < laser_num; ++i) {
    manager->AddSensor(std::make_shared<LidarParameters>(
        ConvertLidarParmsMsgToCalibration(msg.laser_calibrations(i))));
  }
}

void ConvertCameraImageMsgToFrame(const waymo::open_dataset::CameraImage &frame,
                                  ImageFrame *frame2d) {
  // 加载原始数据
  ImageData image_data;
  const int image_size = frame.image().size();
  image_data.data.create(1, image_size, CV_8UC1);
  memcpy(image_data.data.data, frame.image().data(), image_size);
  image_data.type = ImageDataType::kJpeg;

  ImageFile image_file;
  image_file.data = std::make_unique<ImageData>(std::move(image_data));

  frame2d->meta.image_file = std::move(image_file);

  // 拷贝其他数据
  frame2d->sensor_name_id = ConvertCameraNameToWdrID(frame.name());
  frame2d->start_timestamp =
      static_cast<uint64_t>(frame.camera_trigger_time() * 1e3 + 0.5);
  frame2d->stop_timestamp =
      static_cast<uint64_t>(frame.camera_trigger_time() * 1e3 + 0.5);
}

void ConvertLabelBoxMsgToBox2D(const waymo::open_dataset::Label::Box &msg,
                               Box2D *box2d) {
  CHECK_NEAR(msg.center_z(), 0, 1e-6);
  CHECK_NEAR(msg.height(), 0, 1e-6);
  CHECK_NEAR(msg.heading(), 0, 1e-6);

  box2d->x_min = msg.center_x() - msg.length() / 2;
  box2d->y_min = msg.center_y() - msg.width() / 2;
  box2d->w = msg.length();
  box2d->h = msg.width();
}

void ConvertCameraLabelsMsgToFrame(
    const waymo::open_dataset::CameraLabels &frame, ImageFrame *frame2d) {
  CHECK(frame2d->sensor_name_id == ConvertCameraNameToWdrID(frame.name()));

  for (const auto &label : frame.labels()) {
    wdr::Box2D box2d;
    ConvertLabelBoxMsgToBox2D(label.box(), &box2d);

    box2d.label.id = label.type();
    box2d.label.source = Label2DSource::kWaymo;
    frame2d->boxes.push_back(std::move(box2d));
  }
}

void ConvertWaymoFrameMsgToMMFrame(const waymo::open_dataset::Frame &frame,
                                   MultiModalFrame *mmframe) {
  // 构造标定器
  CalibrationManager manager;
  ConvertCalibrationManager(frame.context(), &manager);
  mmframe->SetCalibrationManager(std::move(manager));

  // 构造Image原始数据
  for (const auto &image : frame.images()) {
    ImageFrame frame2d;
    ConvertCameraImageMsgToFrame(image, &frame2d);
    mmframe->add(std::move(frame2d));
  }

  // 填充Box2D
  for (const auto &camera_label : frame.camera_labels()) {
    auto reframe = mmframe->mutable_camera_frame(
        ConvertCameraNameToWdrID(camera_label.name()));
    CHECK(reframe.has_value());
    ConvertCameraLabelsMsgToFrame(camera_label, &reframe->get());
  }
}

}  // namespace wdr::msg
