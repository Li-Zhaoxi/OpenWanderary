#include "wanderary/utils/common_utils.h"

#include <string>
#include <vector>

#include <absl/crc/crc32c.h>
#include <glog/logging.h>
#include <zlib.h>

namespace wdr {

uint32_t ExtendAbslCRC32c(uint32_t init_crc, const char *buf, size_t size) {
  return static_cast<uint32_t>(absl::ExtendCrc32c(
      static_cast<absl::crc32c_t>(init_crc), absl::string_view(buf, size)));
}

void EncodeRawData(const std::string_view &raw, CompressType compress_type,
                   std::vector<unsigned char> *compressed) {
  compressed->clear();
  if (raw.empty()) return;

  if (compress_type == CompressType::kZLIB) {
    const uLong source_len = raw.size();
    uLong dst_len = compressBound(source_len);
    compressed->resize(dst_len);

    // 调用 compress2 进行压缩
    int ret = compress2(compressed->data(), &dst_len,
                        reinterpret_cast<const Bytef *>(raw.data()), source_len,
                        Z_DEFAULT_COMPRESSION);

    if (ret != Z_OK) {
      LOG(FATAL) << "压缩失败，错误码: " << ret;
    }

    // 调整输出缓冲区到实际压缩后的大小
    compressed->resize(dst_len);
  } else {
    LOG(FATAL) << "Unsupported compress type: "
               << CompressType2str(compress_type);
  }
}

void DecodeCompressedData(const std::string_view &compressed,
                          CompressType compress_type,
                          std::vector<unsigned char> *decompressed) {
  decompressed->clear();
  if (compressed.empty()) return;

  if (compress_type == CompressType::kZLIB) {
    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    zs.zalloc = Z_NULL;
    zs.zfree = Z_NULL;
    zs.opaque = Z_NULL;
    zs.avail_in = 0;
    zs.next_in = Z_NULL;

    if (inflateInit(&zs) != Z_OK) {
      LOG(FATAL) << "inflateInit failed";
    }

    // 设置输入数据
    zs.next_in =
        reinterpret_cast<Bytef *>(const_cast<char *>(compressed.data()));
    zs.avail_in = compressed.size();

    // 解压缓冲区
    int ret;
    std::vector<unsigned char> out_buffer(16384);  // 输出块大小
    do {
      zs.next_out = out_buffer.data();
      zs.avail_out = out_buffer.size();

      ret = inflate(&zs, Z_NO_FLUSH);
      if (ret < 0) {
        inflateEnd(&zs);
        LOG(FATAL) << "解压失败，错误码: " << ret << ", msg: " << zs.msg;
      }

      // 将本次解压出的数据追加到结果中
      const size_t have = out_buffer.size() - zs.avail_out;
      decompressed->insert(decompressed->end(), out_buffer.begin(),
                           out_buffer.begin() + have);
    } while (ret != Z_STREAM_END);

    inflateEnd(&zs);
  } else {
    LOG(FATAL) << "Unsupported compress type: "
               << CompressType2str(compress_type);
  }
}

}  // namespace wdr
