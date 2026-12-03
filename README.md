# FaceSwap Pro iOS (Swift + Metal GPU + C++17 + Core ML)

Dự án iOS hoán đổi khuôn mặt video **100% offline**, tự động build ra file `.ipa` chưa ký trên **GitHub Actions (`macos-15`)** theo đặc tả đầy đủ 4 ngôn ngữ.

## Kiến trúc 4 ngôn ngữ
- **Swift (SwiftUI + Vision + Core ML + AVFoundation)**: Giao diện tải **5 góc khuôn mặt** kèm thang đo độ chính xác 3D (`65% → 98%`), cắt đoạn video (Trimmer), chọn 1–5 người trong video, so sánh Trước/Sau và xuất MP4 kiểm tra toàn vẹn + lưu Ảnh an toàn.
- **Metal Shading Language (`FaceSwap/Shaders/FaceSwapKernels.metal`)**: Compute Shader chạy trực tiếp trên GPU Apple Silicon — cân màu da chuẩn **CIE LAB**, làm nét **CAS**, tái tạo hạt phim (**Film Grain**) khử da nhựa và bảo vệ **tóc mái che trán**.
- **C++17 & Objective-C++ (`FaceSwap/Native/`)**: Bộ lọc **One-Euro Filter** chống rung 5 điểm mốc không trễ nháy mắt/khẩu hình, **Umeyama 2D** và **Pose-Aware Embedding Interpolation** (nội suy vector danh tính theo góc quay đầu Yaw/Pitch).
- **Python (`tools/convert_models.py`)**: Tự động tải & chuyển `w600k_r50` (ArcFace), `inswapper_128` + `emap.bin` và tùy chọn `GFPGAN v1.4` (`512×512`) sang Core ML `.mlpackage` FP16 ngay trong GitHub Actions.

## Cách đẩy lên `https://github.com/Leanhbay/FaceSwap` và build `.ipa`
1. Giải nén file ZIP và đẩy toàn bộ nội dung bên trong lên thẳng thư mục gốc của repo `Leanhbay/FaceSwap` (nhánh `main`).
2. Vào tab **Actions** → chọn **Build FaceSwap Pro Unsigned IPA** → bấm **Run workflow** (có thể bật/tắt tùy chọn `include_enhancer` cho GFPGAN 512×512).
3. Tải file **`FaceSwap-Pro-unsigned.ipa`** trong mục **Artifacts** rồi ký cài bằng ESign / Sideloadly / AltStore / SideStore.
