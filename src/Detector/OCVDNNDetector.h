#pragma once

#ifdef USE_OCV_DNN

#include "BaseDetector.h"

#include <opencv2/dnn.hpp>
#include <opencv2/dnn/shape_utils.hpp>

///
/// \brief The OCVDNNDetector class
///
class OCVDNNDetector final : public BaseDetector
{
public:
    OCVDNNDetector(const cv::UMat& colorFrame);
    OCVDNNDetector(const cv::Mat& colorFrame);
    ~OCVDNNDetector(void) = default;

    bool Init(const config_t& config) override;

    void Detect(const cv::UMat& colorFrame) override;

    bool CanGrayProcessing() const override
    {
        return false;
    }

private:
    enum class ModelType
    {
        Unknown,
        YOLOV3,
        YOLOV3_TINY,
        YOLOV4,
        YOLOV4_TINY,
        YOLOV5,
        YOLOV5_OBB,
        YOLOV5Mask,
        YOLOV6,
        YOLOV7,
        YOLOV7Mask,
        YOLOV8,
        YOLOV8_OBB,
        YOLOV8Mask,
        YOLOV9,
        YOLOV10,
        YOLOV11,
        YOLOV11_OBB,
        YOLOV11Mask,
        YOLOV12,
        RFDETR,
        RFDETR_IS,
        DFINE,
        YOLOV13,
        DFINE_IS,
        YOLOV26,
        YOLOV26_OBB,
        YOLOV26Mask,
        YOLOE,
        YOLOEMask
    };

    cv::dnn::Net m_net;

    /// \brief A detection whose instance-segmentation mask can be decoded
    ///        after NMS from the model's prototype output (roadmap M3).
    ///
    /// The YOLO segmentation exports return the mask prototypes once per
    /// forward pass and one vector of mask coefficients per detection, so
    /// the mask is `sigmoid(coeffs * protos)`. Decoding is deferred until
    /// the candidates have been suppressed: only the surviving regions pay
    /// for the matrix product and the mask rasterization.
    struct MaskCandidate
    {
        size_t regionIndex = 0;     ///< Index in the region vector of the crop pass
        cv::Rect crop;              ///< Crop the output was produced for (frame coordinates)
        cv::Mat protos;             ///< CV_32F, [protoChannels, protoHeight * protoWidth]
        std::vector<float> coeffs;  ///< This detection's mask coefficients
        int protoChannels = 0;
        int protoHeight = 0;
        int protoWidth = 0;
    };

    /// \brief Probability threshold that turns the decoded mask into 0/255.
    ///        The TensorRT instance parsers use the same value.
    static constexpr float kMaskThreshold = 0.5f;

    void DetectInCrop(const cv::UMat& colorFrame, const cv::Rect& crop, regions_t& tmpRegions,
                      std::vector<MaskCandidate>& maskCandidates);

    /// \brief Decode the masks of the regions kept by NMS and attach them to
    ///        m_regions[k].m_boxMask (same size as m_regions[k].m_brect).
    void AttachMasks(const std::vector<MaskCandidate>& candidates, const std::vector<size_t>& keptIndices);

    /// \brief Rasterize one prototype-based mask into brect.
    /// \param probs CV_32F [protoHeight, protoWidth] sigmoid probabilities.
    /// \return false when the region does not intersect the crop.
    static bool MaskFromProbs(const cv::Mat& probs, const cv::Rect& brect, const cv::Rect& crop,
                              float threshold, cv::Mat& mask);

    /// \brief Select the prototype output among the forward outputs and make
    ///        a [channels, height * width] view of it.
    /// \return false when the model has no usable prototype output.
    static bool MakeProtoView(const std::vector<cv::Mat>& detections, size_t boxesIndex, MaskCandidate& candidate);

    int m_inWidth = 608;
    int m_inHeight = 608;

    float m_WHRatio = 1.f;
    double m_inScaleFactor = 0.003921; // 1 / 255
    //double m_inScaleFactor = 1.0;
    cv::Scalar m_meanVal = {0, 0, 0};
    float m_confidenceThreshold = 0.24f;
    track_t m_nmsThreshold = static_cast<track_t>(0.4);
    bool m_swapRB = true;
    float m_maxCropRatio = 2.0f;
    ModelType m_netType = ModelType::Unknown;
    std::vector<std::string> m_classNames;
    std::vector<cv::String> m_outNames;
    std::vector<int> m_outLayers;
    std::vector<std::string> m_outLayerTypes;
    cv::UMat m_inputBlob;
    bool m_netMismatchLogged = false;
    bool m_maskShapeMismatchLogged = false;

    // The number of the forward outputs the parser for this model type
    // actually indexes: DetectInCrop rejects a model that produced fewer
    // outputs than its net_type expects (a version/export mismatch used to
    // be an out-of-bounds std::vector access - roadmap H19).
    static size_t ExpectedOutCount(ModelType netType);

#ifdef H19_TEST_ACCESS
    friend class H19Test;
#endif

#ifdef C6_TEST_ACCESS
    friend class C6Test;
#endif

#ifdef MASK_TEST_ACCESS
    friend class MaskTest;
#endif

    void ParseOldYOLO(const cv::Rect& crop, const std::vector<cv::Mat>& detections, regions_t& tmpRegions);

    void ParseYOLOv5(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseYOLOv8(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseYOLOv9(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseYOLOv10(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseYOLOv11(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseYOLOv5_8_11_obb(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseYOLOv5_8_11_seg(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions,
                              std::vector<MaskCandidate>* maskCandidates = nullptr);
    void ParseRFDETR(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseRFDETR_IS(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseDFINE(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseDFINE_IS(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseYOLOv26(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseYOLOv26_obb(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseYOLOv26_seg(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions,
                          std::vector<MaskCandidate>* maskCandidates = nullptr);
    void ParseYOLOE(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions);
    void ParseYOLOEMask(const cv::Rect& crop, std::vector<cv::Mat>& detections, regions_t& tmpRegions,
                        std::vector<MaskCandidate>* maskCandidates = nullptr);
};

#endif
