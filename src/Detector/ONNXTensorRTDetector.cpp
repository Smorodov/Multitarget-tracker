#include <fstream>
#include "ONNXTensorRTDetector.h"
#include "mtracking/nms.h"

namespace
{
// Config values come from INI/KeyVal and may be malformed. std::stoi/stof/
// stoul throw std::invalid_argument/std::out_of_range, which used to escape
// Init() and terminate the process (roadmap M13). Fall back to the default.
int ParseIntSafe(const std::string& s, int defVal)
{
    try
    {
        return std::stoi(s);
    }
    catch (const std::exception&)
    {
        std::cerr << "ONNXTensorRTDetector: invalid integer value: " << s << std::endl;
        return defVal;
    }
}

float ParseFloatSafe(const std::string& s, float defVal)
{
    try
    {
        return std::stof(s);
    }
    catch (const std::exception&)
    {
        std::cerr << "ONNXTensorRTDetector: invalid float value: " << s << std::endl;
        return defVal;
    }
}

size_t ParseSizeSafe(const std::string& s, size_t defVal)
{
    try
    {
        return static_cast<size_t>(std::stoul(s));
    }
    catch (const std::exception&)
    {
        std::cerr << "ONNXTensorRTDetector: invalid integer value: " << s << std::endl;
        return defVal;
    }
}
}

///
/// \brief ONNXTensorRTDetector::ONNXTensorRTDetector
/// \param colorFrame
///
ONNXTensorRTDetector::ONNXTensorRTDetector(const cv::UMat& colorFrame)
    : BaseDetector(colorFrame)
{
	m_localConfig.m_calibrationImageListFileTxt = "";
	m_localConfig.m_inferencePrecision = tensor_rt::FP32;
	m_localConfig.m_netType = tensor_rt::YOLOV8;
	m_localConfig.m_detectThresh = 0.5f;
	m_localConfig.m_gpuInd = 0;
}

///
/// \brief ONNXTensorRTDetector::ONNXTensorRTDetector
/// \param colorFrame
///
ONNXTensorRTDetector::ONNXTensorRTDetector(const cv::Mat& colorFrame)
    : BaseDetector(colorFrame)
{
	m_localConfig.m_calibrationImageListFileTxt = "";
	m_localConfig.m_inferencePrecision = tensor_rt::FP32;
	m_localConfig.m_netType = tensor_rt::YOLOV8;
	m_localConfig.m_detectThresh = 0.5f;
	m_localConfig.m_gpuInd = 0;
}

///
/// \brief ONNXTensorRTDetector::Init
/// \return
///
bool ONNXTensorRTDetector::Init(const config_t& config)
{
	//std::cout << "YoloTensorRTDetector::Init" << std::endl;

	m_detector.reset();

	auto modelConfiguration = config.find("modelConfiguration");
	auto modelBinary = config.find("modelBinary");
	if (modelConfiguration == config.end() || modelBinary == config.end())
		return false;

	auto confidenceThreshold = config.find("confidenceThreshold");
	if (confidenceThreshold != config.end())
		m_localConfig.m_detectThresh = ParseFloatSafe(confidenceThreshold->second, 0.5f);

	auto gpuId = config.find("gpuId");
	if (gpuId != config.end())
		m_localConfig.m_gpuInd = std::max(0, ParseIntSafe(gpuId->second, 0));

	auto maxBatch = config.find("maxBatch");
	if (maxBatch != config.end())
        m_batchSize = std::max(1, ParseIntSafe(maxBatch->second, 1));
	m_localConfig.m_batchSize = static_cast<uint32_t>(m_batchSize);

    auto videoMemory = config.find("video_memory");
    if (videoMemory != config.end())
        m_localConfig.m_videoMemory = ParseSizeSafe(videoMemory->second, 0);

    m_localConfig.m_fileModelCfg = modelConfiguration->second;
    m_localConfig.m_fileModelWeights = modelBinary->second;

    auto inference_precision = config.find("inference_precision");
    if (inference_precision != config.end())
    {
        std::map<std::string, tensor_rt::Precision> dictPrecision;
        dictPrecision["INT8"] = tensor_rt::INT8;
        dictPrecision["FP16"] = tensor_rt::FP16;
        dictPrecision["FP32"] = tensor_rt::FP32;
		dictPrecision["FP8"] = tensor_rt::FP8;
        auto precision = dictPrecision.find(inference_precision->second);
        if (precision != dictPrecision.end())
            m_localConfig.m_inferencePrecision = precision->second;
    }

	auto net_type = config.find("net_type");
	if (net_type != config.end())
	{
		std::map<std::string, tensor_rt::ModelType> dictNetType;
		dictNetType["YOLOV3"] = tensor_rt::YOLOV3;
		dictNetType["YOLOV4"] = tensor_rt::YOLOV4;
		dictNetType["YOLOV4_TINY"] = tensor_rt::YOLOV4_TINY;
        dictNetType["YOLOV5"] = tensor_rt::YOLOV5;
        dictNetType["YOLOV6"] = tensor_rt::YOLOV6;
        dictNetType["YOLOV7"] = tensor_rt::YOLOV7;
		dictNetType["YOLOV7Mask"] = tensor_rt::YOLOV7Mask;
		dictNetType["YOLOV8"] = tensor_rt::YOLOV8;
		dictNetType["YOLOV8_OBB"] = tensor_rt::YOLOV8_OBB;
		dictNetType["YOLOV8Mask"] = tensor_rt::YOLOV8Mask;
		dictNetType["YOLOV9"] = tensor_rt::YOLOV9;
		dictNetType["YOLOV10"] = tensor_rt::YOLOV10;
		dictNetType["YOLOV11"] = tensor_rt::YOLOV11;
		dictNetType["YOLOV11_OBB"] = tensor_rt::YOLOV11_OBB;
		dictNetType["YOLOV11Mask"] = tensor_rt::YOLOV11Mask;
		dictNetType["YOLOV12"] = tensor_rt::YOLOV12;
		dictNetType["RFDETR"] = tensor_rt::RFDETR;
		dictNetType["RFDETR_IS"] = tensor_rt::RFDETR_IS;
		dictNetType["DFINE"] = tensor_rt::DFINE;
		dictNetType["YOLOV13"] = tensor_rt::YOLOV13;
		dictNetType["DFINE_IS"] = tensor_rt::DFINE_IS;
		dictNetType["YOLOV26"] = tensor_rt::YOLOV26;
		dictNetType["YOLOV26_OBB"] = tensor_rt::YOLOV26_OBB;
		dictNetType["YOLOV26Mask"] = tensor_rt::YOLOV26Mask;
		dictNetType["YOLOE"] = tensor_rt::YOLOE;
		dictNetType["YOLOEMask"] = tensor_rt::YOLOEMask;

		auto netType = dictNetType.find(net_type->second);
		if (netType != dictNetType.end())
			m_localConfig.m_netType = netType->second;
		else
		{
			std::cerr << "ONNXTensorRTDetector: unknown net_type = " << net_type->second << std::endl;
			return false;
		}
	}

	auto classNames = config.find("classNames");
	if (classNames != config.end())
	{
		std::ifstream classNamesFile(classNames->second);
		if (!classNamesFile.is_open())
		{
			std::cerr << "ONNXTensorRTDetector: can not open class names file " << classNames->second << std::endl;
			return false;
		}

		m_classNames.clear();
		std::string className;
		for (; std::getline(classNamesFile, className); )
		{
			className.erase(className.find_last_not_of(" \t\n\r\f\v") + 1);
			m_classNames.push_back(className);
		}
		// A trailing blank line must not shift class indices or fail
		// validation; internal blank lines stay and are rejected below.
		while (!m_classNames.empty() && m_classNames.back().empty())
			m_classNames.pop_back();
		if (!FillTypesMap(m_classNames))
		{
			std::cerr << "ONNXTensorRTDetector: unknown types in class names file " << classNames->second << std::endl;
			return false;
		}
	}

	m_classesWhiteList.clear();
	auto whiteRange = config.equal_range("white_list");
	for (auto it = whiteRange.first; it != whiteRange.second; ++it)
	{
		const objtype_t type = TypeConverter::Str2Type(it->second);
		if (type != bad_type)
			m_classesWhiteList.insert(type);
		else
			std::cerr << "ONNXTensorRTDetector: unknown white_list type \""
				<< it->second << "\" (ignored)" << std::endl;
	}

	auto maxCropRatio = config.find("maxCropRatio");
	if (maxCropRatio != config.end())
		m_maxCropRatio = ParseFloatSafe(maxCropRatio->second, -1.f);


	std::cout << "ONNXTensorRTDetector::Init: tensor_rt::Detector" << std::endl;
	m_detector = std::make_unique<tensor_rt::Detector>();
	if (!m_detector->Init(m_localConfig))
	{
		std::cerr << "ONNXTensorRTDetector::Init: TensorRT detector initialization failed" << std::endl;
		m_detector.reset();
		return false;
	}

	std::cout << "ONNXTensorRTDetector::Init: detector initialized successfully" << std::endl;

	return true;
}

///
/// \brief ONNXTensorRTDetector::Detect
/// \param gray
///
void ONNXTensorRTDetector::Detect(const cv::UMat& colorFrame)
{
    m_regions.clear();

    if (!m_detector)
        return;

	cv::Mat colorMat = colorFrame.getMat(cv::ACCESS_READ);

#define DRAW_MASK 0
#if DRAW_MASK
	cv::Mat img = colorMat.clone();
	std::vector<cv::Scalar> color;
	srand(time(0));
	for (int i = 0; i < m_classNames.size(); i++)
	{
		int b = rand() % 256;
		int g = rand() % 256;
		int r = rand() % 256;
		color.emplace_back(b, g, r);
	}
	cv::Mat mask = img.clone();
#endif

    if (m_maxCropRatio <= 0)
    {
        std::vector<cv::Mat> batch = { colorMat };
        std::vector<tensor_rt::BatchResult> detects;
        m_detector->Detect(batch, detects);
        for (const tensor_rt::BatchResult& dets : detects)
        {
            for (const tensor_rt::Result& bbox : dets)
            {
				if (m_classesWhiteList.empty() || m_classesWhiteList.find(T2T(bbox.m_id)) != std::end(m_classesWhiteList))
				{
					m_regions.emplace_back(bbox.m_rrect, bbox.m_brect, T2T(bbox.m_id), bbox.m_prob, bbox.m_boxMask);

					//std::cout << "YoloTensorRTDetector::Detect: bbox.m_rrect " << bbox.m_rrect.center << ", " << bbox.m_rrect.angle << ", " << bbox.m_rrect.size << std::endl;
					//std::cout << "YoloTensorRTDetector::Detect: m_regions.back().m_rrect " << m_regions.back().m_rrect.center << ", " << m_regions.back().m_rrect.angle << ", " << m_regions.back().m_rrect.size << std::endl;
#if DRAW_MASK
					rectangle(img, bbox.m_brect, color[bbox.m_id], 2, 8);
					mask(bbox.m_brect).setTo(color[bbox.m_id], bbox.m_boxMask);
#endif
				}
            }
        }
#if DRAW_MASK
		cv::addWeighted(img, 0.5, mask, 0.5, 0, img);
		cv::imshow("mask", mask);
		cv::waitKey(1);
#endif
    }
    else
    {
        std::vector<cv::Rect> crops = GetCrops(m_maxCropRatio, m_detector->GetInputSize(), colorMat.size());
        //std::cout << "Image on " << crops.size() << " crops with size " << crops.front().size() << ", input size " << m_detector->GetInputSize() << ", batch " << m_batchSize << ", frame " << colorMat.size() << std::endl;
        regions_t tmpRegions;
        std::vector<cv::Mat> batch;
        batch.reserve(m_batchSize);
        for (size_t i = 0; i < crops.size(); i += m_batchSize)
        {
            size_t batchSize = std::min(static_cast<size_t>(m_batchSize), crops.size() - i);
			batch.clear();
			for (size_t j = 0; j < batchSize; ++j)
			{
				batch.emplace_back(colorMat, crops[i + j]);
			}
			std::vector<tensor_rt::BatchResult> detects;
			m_detector->Detect(batch, detects);
			
			for (size_t j = 0; j < batchSize; ++j)
			{
				const auto& crop = crops[i + j];
				//std::cout << "batch " << (i / batchSize) << ", crop " << (i + j) << ": " << crop << std::endl;

				for (const tensor_rt::Result& bbox : detects[j])
				{
					if (m_classesWhiteList.empty() || m_classesWhiteList.find(T2T(bbox.m_id)) != std::end(m_classesWhiteList))
					{
						cv::RotatedRect newRRect(bbox.m_rrect);
						newRRect.center.x += crop.x;
						newRRect.center.y += crop.y;
						tmpRegions.emplace_back(newRRect, T2T(bbox.m_id), bbox.m_prob);
					}
				}
			}
        }

		if (crops.size() > 1)
		{
			nms3<CRegion>(tmpRegions, m_regions, static_cast<track_t>(0.4),
				[](const CRegion& reg) { return reg.m_brect; },
				[](const CRegion& reg) { return reg.m_confidence; },
				[](const CRegion& reg) { return reg.m_type; },
				0, static_cast<track_t>(0));
			//std::cout << "nms for " << tmpRegions.size() << " objects - result " << m_regions.size() << std::endl;
		}
		else
		{
			// A frame smaller than the network input produces exactly one crop.
			// NMS is a no-op there, but it used to be the only path that copied
			// the crop results into m_regions, so those detections were dropped
			// (600x600 SAT-MTB frames with max_crop_ratio=1 yielded zero boxes).
			m_regions = std::move(tmpRegions);
		}
    }
}

///
/// \brief ONNXTensorRTDetector::Detect
/// \param frames
/// \param regions
///
void ONNXTensorRTDetector::Detect(const std::vector<cv::UMat>& frames, std::vector<regions_t>& regions)
{
    if (!m_detector || frames.empty() || regions.size() < frames.size())
        return;

    if (frames.size() == 1)
    {
        Detect(frames.front());
        regions[0].assign(std::begin(m_regions), std::end(m_regions));
    }
    else
    {
        std::vector<cv::Mat> batch;
        for (const auto& frame : frames)
        {
            batch.emplace_back(frame.getMat(cv::ACCESS_READ));
        }

        std::vector<tensor_rt::BatchResult> detects;
        m_detector->Detect(batch, detects);
        for (size_t i = 0; i < detects.size(); ++i)
        {
            const tensor_rt::BatchResult& dets = detects[i];
            for (const tensor_rt::Result& bbox : dets)
            {
				if (m_classesWhiteList.empty() || m_classesWhiteList.find(T2T(bbox.m_id)) != std::end(m_classesWhiteList))
					regions[i].emplace_back(bbox.m_rrect, T2T(bbox.m_id), bbox.m_prob);
            }
        }
        m_regions.assign(std::begin(regions.back()), std::end(regions.back()));
    }
}

///
/// \brief CalcMotionMap
/// \param frame
///
void ONNXTensorRTDetector::CalcMotionMap(cv::Mat& frame)
{
	if (m_localConfig.m_netType == tensor_rt::YOLOV7Mask
		|| m_localConfig.m_netType == tensor_rt::YOLOV8Mask
		|| m_localConfig.m_netType == tensor_rt::YOLOV11Mask
		|| m_localConfig.m_netType == tensor_rt::YOLOV26Mask)
	{
		static std::vector<cv::Scalar> color;
		if (color.empty())
		{
			srand((unsigned int)time(0));
			for (int i = 0; i < m_classNames.size(); i++)
			{
				int b = rand() % 256;
				int g = rand() % 256;
				int r = rand() % 256;
				color.emplace_back(b, g, r);
			}
		}
		cv::Mat mask = frame.clone();

		for (const auto& region : m_regions)
		{
			//cv::rectangle(frame, region.m_brect, color[region.m_type], 2, 8);
			if (!region.m_boxMask.empty())
				mask(region.m_brect).setTo(color[region.m_type], region.m_boxMask);
		}
		cv::addWeighted(frame, 0.5, mask, 0.5, 0, frame);
	}
	else
	{
		BaseDetector::CalcMotionMap(frame);
	}
}
