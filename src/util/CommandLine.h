#pragma once

///
/// \brief Command-line keys shared by the example and AsyncDetector apps.
/// Both used to define the same capture/playback options in their own
/// `keys` strings (roadmap M45). An app appends its own keys to this one.
///
namespace mtutil
{

inline const char* CommonCaptureKeys()
{
    return
        "{ @1                  |../data/atrium.avi  | movie file | }"
        "{ sf start_frame      |0                   | Start a video from this position | }"
        "{ ef end_frame        |0                   | Play a video to this position (if 0 then played to the end of file) | }"
        "{ ed end_delay        |0                   | Delay in milliseconds after video ending | }"
        "{ o  out              |                    | Name of result video file | }"
        "{ show_logs           |info                | Show Trackers logs: trace, debug, info, warning, error, critical, off | }"
        "{ g gpu               |0                   | Use OpenCL acceleration | }"
        "{ contrast_adjustment |0                   | Use contrast adjustment for frames before detection | }";
}

} // namespace mtutil
