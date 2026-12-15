#include "AsyncDetector.h"

#include <opencv2/opencv.hpp>
#include <opencv2/core/ocl.hpp>

#include "util/CommandLine.h"

// ----------------------------------------------------------------------

static void Help()
{
    printf("\nExample of the AsyncDetector\n"
           "Usage: \n"
           "          ./AsyncDetector <path to movie file> [--start_frame]=<start a video from this position> [--end_frame]=<play a video to this position> [--end_delay]=<delay in milliseconds after video ending> [--out]=<name of result video file> [--show_logs]=<show logs> [--settings]=<ini file> [--mot_res]=<MOTChallenge results file> \n\n"
           "Press:\n"
           "\'m\' key for change mode: play|pause. When video is paused you can press any key for get next frame. \n\n"
           "Press Esc to exit from video \n\n"
           );
}

const std::string keys = std::string(mtutil::CommonCaptureKeys()) +
    "{ s settings         |                    | Path to the ini file with tracking settings | }"
    "{ no_show             |0                   | Do not show video windows (for batch runs and benchmarks) | }"
    "{ mot_res             |                    | Path to the txt file in MOTChallenge format with tracking result | }";

// ----------------------------------------------------------------------

int main(int argc, char** argv)
{
    Help();

    cv::CommandLineParser parser(argc, argv, keys);

    bool useOCL = parser.get<int>("gpu") ? 1 : 0;
    cv::ocl::setUseOpenCL(useOCL);
    std::cout << (cv::ocl::useOpenCL() ? "OpenCL is enabled" : "OpenCL not used") << std::endl;

    AsyncDetector asyncDetector(parser);
	asyncDetector.Process();

#ifndef SILENT_WORK
    cv::destroyAllWindows();
#endif

	std::cout << "Correct exit" << std::endl;
    return 0;
}
