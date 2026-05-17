#include <vector>

#include <glog/logging.h>
#include <gtest/gtest.h>

#include "wanderary/utils/common_utils.h"

TEST(CRC, ExtendAbslCRC32c) {
  const uint64_t length = 4416964;
  const uint32_t gt_crc = 3275706847;
  const uint32_t mask_delta = 0xa282ead8ul;

  const uint32_t crc = wdr::ExtendAbslCRC32c(
      0, reinterpret_cast<const char*>(&length), sizeof(length));
  const uint32_t masked_crc = ((crc >> 15) | (crc << 17)) + mask_delta;

  EXPECT_EQ(masked_crc, gt_crc);
}

TEST(EncodeDecodeData, ZLIB) {
  // 构造数据
  constexpr int num = 100000;
  std::vector<int> data(num);
  for (int k = 0; k < num; k++) data[k] = k;
  std::vector<unsigned char> compressed;
  const CompressType compress_type = CompressType::kZLIB;

  /* 数据编码 */

  // 将 int* 转为 const char*, 构造 string_view（注意：它不包含
  // '\0'，只是字节视图）
  const char* bytePtr = reinterpret_cast<const char*>(data.data());
  const size_t byteSize = data.size() * sizeof(int);  // 总字节数
  wdr::EncodeRawData(std::string_view(bytePtr, byteSize), compress_type,
                     &compressed);
  LOG(INFO) << "compressed byte size: " << compressed.size()
            << ", raw byte size: " << byteSize;

  /* 数据解码 */
  std::vector<unsigned char> decoded;
  wdr::DecodeCompressedData(
      std::string_view(reinterpret_cast<const char*>(compressed.data()),
                       compressed.size()),
      compress_type, &decoded);
  const size_t decodedSize = decoded.size();
  EXPECT_EQ(decodedSize, byteSize);
  if (decodedSize != byteSize) return;
  const int* ptr = reinterpret_cast<const int*>(decoded.data());
  for (int k = 0; k < num; k++) EXPECT_EQ(ptr[k], k) << "at index " << k;
}
