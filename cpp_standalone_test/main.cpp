#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>

const std::vector<std::string> CLASS_NAMES = {"sky_block", "earth_block_red", "earth_block_blue"};

struct ObjectDetection {
    int class_id;
    std::string label;
    float confidence;
    cv::Rect box;
    cv::Mat mask;
    std::vector<cv::Point> contour;
    cv::Point2f centroid;
    float angle_deg = 0.0f;
    float red_ratio = 0.0f;
    float blue_ratio = 0.0f;
};

struct Tower {
    int id;
    std::vector<ObjectDetection> stack_bottom_to_top;
    std::string sequence_str;
    bool is_valid_tower;
};

// Evaluasi rasio warna Merah & Biru di dalam area Mask Poligon
void evaluateMaskColors(const cv::Mat& bgr_roi, const cv::Mat& mask_roi, float& red_ratio, float& blue_ratio) {
    if (bgr_roi.empty() || mask_roi.empty()) return;

    int total_px = cv::countNonZero(mask_roi);
    if (total_px < 10) return;

    cv::Mat hsv;
    cv::cvtColor(bgr_roi, hsv, cv::COLOR_BGR2HSV);

    cv::Mat r1, r2, red_mask, blue_mask;
    cv::inRange(hsv, cv::Scalar(0, 50, 40), cv::Scalar(14, 255, 255), r1);
    cv::inRange(hsv, cv::Scalar(166, 50, 40), cv::Scalar(179, 255, 255), r2);
    cv::bitwise_or(r1, r2, red_mask);
    cv::bitwise_and(red_mask, mask_roi, red_mask);

    cv::inRange(hsv, cv::Scalar(95, 50, 40), cv::Scalar(135, 255, 255), blue_mask);
    cv::bitwise_and(blue_mask, mask_roi, blue_mask);

    red_ratio  = static_cast<float>(cv::countNonZero(red_mask)) / total_px;
    blue_ratio = static_cast<float>(cv::countNonZero(blue_mask)) / total_px;
}

// Analisis susunan Tower dari bawah ke atas tanpa perlu training ulang
std::vector<Tower> analyzeTowers(std::vector<ObjectDetection>& objects) {
    std::vector<Tower> towers;
    std::sort(objects.begin(), objects.end(), [](const ObjectDetection& a, const ObjectDetection& b) {
        return a.centroid.y > b.centroid.y;
    });

    std::vector<bool> used(objects.size(), false);
    int tower_id = 0;

    for (size_t i = 0; i < objects.size(); ++i) {
        if (used[i]) continue;

        Tower t;
        t.id = ++tower_id;
        t.stack_bottom_to_top.push_back(objects[i]);
        used[i] = true;

        ObjectDetection current_top = objects[i];

        for (size_t j = i + 1; j < objects.size(); ++j) {
            if (used[j]) continue;

            float dx = std::abs(objects[j].centroid.x - current_top.centroid.x);
            float max_dx = std::max(current_top.box.width, objects[j].box.width) * 0.65f;

            float upper_bottom = objects[j].box.y + objects[j].box.height;
            float lower_top = current_top.box.y;
            float dy_gap = std::abs(lower_top - upper_bottom);
            float max_gap = current_top.box.height * 0.55f;

            if (dx < max_dx && dy_gap < max_gap) {
                t.stack_bottom_to_top.push_back(objects[j]);
                current_top = objects[j];
                used[j] = true;
            }
        }

        std::string seq = "";
        for (size_t k = 0; k < t.stack_bottom_to_top.size(); ++k) {
            if (k > 0) seq += " -> ";
            int cid = t.stack_bottom_to_top[k].class_id;
            if (cid == 0) seq += "SKY";
            else if (cid == 1) seq += "RED";
            else if (cid == 2) seq += "BLUE";
        }
        t.sequence_str = seq;

        t.is_valid_tower = (t.stack_bottom_to_top.size() >= 2 &&
                            t.stack_bottom_to_top.back().class_id == 0);

        if (t.stack_bottom_to_top.size() >= 2) {
            towers.push_back(t);
        }
    }
    return towers;
}

int main(int argc, char** argv) {
    std::string model_path = "/home/almastrif/krai2027_vision/models/krai2027_seg_v1/weights/best.onnx";
    if (argc > 1) model_path = argv[1];

    std::cout << "[INFO] Memuat model dengan ONNX Runtime: " << model_path << std::endl;

    // 1. Inisialisasi ONNX Runtime Session
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "KraiVision");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(4);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    Ort::Session session(env, model_path.c_str(), session_options);
    Ort::AllocatorWithDefaultOptions allocator;

    // Ambil nama input & output layer secara otomatis
    std::vector<std::string> input_names_str;
    std::vector<const char*> input_names;
    for (size_t i = 0; i < session.GetInputCount(); ++i) {
        auto name = session.GetInputNameAllocated(i, allocator);
        input_names_str.push_back(name.get());
    }
    for (const auto& s : input_names_str) input_names.push_back(s.c_str());

    std::vector<std::string> output_names_str;
    std::vector<const char*> output_names;
    for (size_t i = 0; i < session.GetOutputCount(); ++i) {
        auto name = session.GetOutputNameAllocated(i, allocator);
        output_names_str.push_back(name.get());
    }
    for (const auto& s : output_names_str) output_names.push_back(s.c_str());

    // 2. Buka Kamera (Atau ganti 0 dengan path video jika ingin tes pakai video)
    cv::VideoCapture cap(6, cv::CAP_V4L2);
    if (!cap.isOpened()) {
        cap.open(0);
        if (!cap.isOpened()) {
            std::cerr << "[ERROR] Kamera tidak dapat dibuka!" << std::endl;
            return -1;
        }
    }

    int team_mode = 0;
    std::string win_name = "KRAI 2027 - C++ ONNX Runtime Vision";
    cv::namedWindow(win_name, cv::WINDOW_NORMAL);
    cv::createTrackbar("Skyblock Scale Thresh", win_name, nullptr, 600);
    cv::setTrackbarPos("Skyblock Scale Thresh", win_name, 280);

    std::cout << "=== KONTROL KEYBOARD ===" << std::endl;
    std::cout << " [T] : Ganti Filter Tim (ALL -> TEAM RED -> TEAM BLUE)" << std::endl;
    std::cout << " [Q] / [ESC] : Keluar" << std::endl;

    std::vector<int64_t> input_shape = {1, 3, 640, 640};
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    cv::Mat frame;
    while (cap.read(frame)) {
        if (frame.empty()) continue;

        int scale_thresh_slider = cv::getTrackbarPos("Skyblock Scale Thresh", win_name);

        // Preprocessing ke Tensor NCHW [1, 3, 640, 640]
        cv::Mat blob;
        cv::dnn::blobFromImage(frame, blob, 1.0f / 255.0f, cv::Size(640, 640), cv::Scalar(), true, false);

        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, blob.ptr<float>(), blob.total(), input_shape.data(), input_shape.size());

        // Jalankan Inferensi ONNX Runtime (Bebas Bug OpenCV 4.6!)
        auto output_tensors = session.Run(
            Ort::RunOptions{nullptr},
            input_names.data(), &input_tensor, 1,
            output_names.data(), output_names.size());

        // Output 0: Deteksi [1, 39, 8400]
        float* out0_ptr = output_tensors[0].GetTensorMutableData<float>();
        auto out0_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
        int num_channels = static_cast<int>(out0_shape[1]); // 39
        int num_anchors  = static_cast<int>(out0_shape[2]); // 8400
        int num_classes  = static_cast<int>(CLASS_NAMES.size()); // 3

        cv::Mat det_2d(num_channels, num_anchors, CV_32F, out0_ptr);
        cv::Mat det_output;
        cv::transpose(det_2d, det_output); // [8400, 39]

        // Output 1: Proto Mask [1, 32, 160, 160]
        cv::Mat proto_reshaped;
        if (output_tensors.size() > 1) {
            float* out1_ptr = output_tensors[1].GetTensorMutableData<float>();
            auto out1_shape = output_tensors[1].GetTensorTypeAndShapeInfo().GetShape();
            int proto_c = static_cast<int>(out1_shape[1]); // 32
            int proto_h = static_cast<int>(out1_shape[2]); // 160
            int proto_w = static_cast<int>(out1_shape[3]); // 160
            proto_reshaped = cv::Mat(proto_c, proto_h * proto_w, CV_32F, out1_ptr);
        }

        float x_factor = static_cast<float>(frame.cols) / 640.0f;
        float y_factor = static_cast<float>(frame.rows) / 640.0f;

        std::vector<int> class_ids;
        std::vector<float> confidences;
        std::vector<cv::Rect> boxes;
        std::vector<cv::Mat> mask_coeffs;

        for (int i = 0; i < num_anchors; ++i) {
            float* row = det_output.ptr<float>(i);
            float* scores = row + 4;

            int best_cls = 0;
            float max_score = scores[0];
            for (int c = 1; c < num_classes; ++c) {
                if (scores[c] > max_score) {
                    max_score = scores[c];
                    best_cls = c;
                }
            }

            if (max_score > 0.45f) {
                float cx = row[0], cy = row[1], w = row[2], h = row[3];
                int left   = static_cast<int>((cx - 0.5f * w) * x_factor);
                int top    = static_cast<int>((cy - 0.5f * h) * y_factor);
                int width  = static_cast<int>(w * x_factor);
                int height = static_cast<int>(h * y_factor);

                cv::Rect clipped_box = cv::Rect(left, top, width, height) & cv::Rect(0, 0, frame.cols, frame.rows);
                if (clipped_box.width <= 5 || clipped_box.height <= 5) continue;

                boxes.push_back(clipped_box);
                confidences.push_back(max_score);
                class_ids.push_back(best_cls);

                if (!proto_reshaped.empty() && num_channels >= (4 + num_classes + 32)) {
                    cv::Mat coeff(1, 32, CV_32FC1, row + 4 + num_classes);
                    mask_coeffs.push_back(coeff.clone());
                }
            }
        }

        // NMS
        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, confidences, 0.45f, 0.45f, indices);

        std::vector<ObjectDetection> detected_objects;

        for (int idx : indices) {
            ObjectDetection obj;
            obj.class_id   = class_ids[idx];
            obj.label      = CLASS_NAMES[obj.class_id];
            obj.confidence = confidences[idx];
            obj.box        = boxes[idx];
            obj.centroid   = cv::Point2f(obj.box.x + obj.box.width * 0.5f, obj.box.y + obj.box.height * 0.5f);

            if (!proto_reshaped.empty() && idx < static_cast<int>(mask_coeffs.size())) {
                cv::Mat matmul_res = mask_coeffs[idx] * proto_reshaped; // [1, 25600]
                cv::Mat mask_160_raw(160, 160, CV_32F, matmul_res.ptr<float>());

                cv::Mat exp_mat;
                cv::exp(-mask_160_raw, exp_mat);
                cv::Mat mask_160 = 1.0f / (1.0f + exp_mat);

                cv::Rect roi_160(
                    std::max(0, static_cast<int>(obj.box.x / x_factor * 0.25f)),
                    std::max(0, static_cast<int>(obj.box.y / y_factor * 0.25f)),
                    std::max(1, static_cast<int>(obj.box.width / x_factor * 0.25f)),
                    std::max(1, static_cast<int>(obj.box.height / y_factor * 0.25f))
                );
                roi_160 &= cv::Rect(0, 0, 160, 160);

                if (roi_160.width > 0 && roi_160.height > 0) {
                    cv::Mat sub_mask;
                    cv::resize(mask_160(roi_160), sub_mask, obj.box.size());
                    obj.mask = sub_mask > 0.5f;

                    std::vector<std::vector<cv::Point>> contours;
                    cv::findContours(obj.mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
                    if (!contours.empty()) {
                        auto max_it = std::max_element(contours.begin(), contours.end(),
                            [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
                                return cv::contourArea(a) < cv::contourArea(b);
                            });
                        for (auto& pt : *max_it) {
                            obj.contour.push_back(pt + obj.box.tl());
                        }
                        cv::RotatedRect rot_rect = cv::minAreaRect(*max_it);
                        obj.angle_deg = rot_rect.angle;
                    }
                }
            }

            evaluateMaskColors(frame(obj.box), obj.mask, obj.red_ratio, obj.blue_ratio);

            float y_bottom = static_cast<float>(obj.box.y + obj.box.height);
            float norm_y = std::max(0.2f, y_bottom / static_cast<float>(frame.rows));
            float rel_scale = obj.box.width / norm_y;

            if (obj.class_id != 0 && obj.red_ratio > 0.15f && obj.blue_ratio > 0.15f) {
                obj.class_id = 0;
                obj.label = "sky_block (DualColor)";
            } else if (obj.class_id != 0 && rel_scale > static_cast<float>(scale_thresh_slider)) {
                obj.class_id = 0;
                obj.label = "sky_block (ScaleFix)";
            }

            if (team_mode == 1 && obj.class_id == 2) continue;
            if (team_mode == 2 && obj.class_id == 1) continue;

            detected_objects.push_back(obj);
        }

        std::vector<Tower> towers = analyzeTowers(detected_objects);

        cv::Mat overlay = frame.clone();
        for (const auto& obj : detected_objects) {
            cv::Scalar color = (obj.class_id == 0) ? cv::Scalar(0, 255, 255) :
                               (obj.class_id == 1) ? cv::Scalar(0, 0, 255)   :
                                                     cv::Scalar(255, 100, 0);

            if (!obj.contour.empty()) {
                std::vector<std::vector<cv::Point>> pts = {obj.contour};
                cv::drawContours(overlay, pts, -1, color, cv::FILLED);
                cv::drawContours(frame, pts, -1, color, 2);
            } else {
                cv::rectangle(frame, obj.box, color, 2);
            }

            cv::circle(frame, obj.centroid, 4, cv::Scalar(255, 255, 255), -1);
            std::string info = obj.label + " " + cv::format("%.0f%%", obj.confidence * 100);
            cv::putText(frame, info, cv::Point(obj.box.x, std::max(20, obj.box.y - 8)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 2);
        }
        cv::addWeighted(overlay, 0.30, frame, 0.70, 0, frame);

        for (const auto& t : towers) {
            cv::Scalar t_color = t.is_valid_tower ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255);
            for (size_t k = 0; k + 1 < t.stack_bottom_to_top.size(); ++k) {
                cv::line(frame, t.stack_bottom_to_top[k].centroid,
                         t.stack_bottom_to_top[k + 1].centroid, t_color, 3);
            }
            cv::Point top_pt = t.stack_bottom_to_top.back().box.tl();
            std::string t_text = "TOWER #" + std::to_string(t.id) + " [" + t.sequence_str + "]";
            cv::putText(frame, t_text, cv::Point(top_pt.x, std::max(25, top_pt.y - 25)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.65, t_color, 2);
        }

        std::string mode_str = (team_mode == 0) ? "MODE: ALL OBJECTS" :
                               (team_mode == 1) ? "MODE: RED TEAM (Ignore Blue)" :
                                                  "MODE: BLUE TEAM (Ignore Red)";
        cv::putText(frame, mode_str + " [Press 'T' to switch]", cv::Point(15, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);

        cv::imshow(win_name, frame);

        char key = (char)cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') break;
        if (key == 't' || key == 'T') team_mode = (team_mode + 1) % 3;
    }

    return 0;
}
