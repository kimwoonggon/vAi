/*=============================================================================
  Written by   (contributor)
  Processing   SmolVLM2 image input: the port of HuggingFace's
               SmolVLMImageProcessorPil and of the prompt layout
               SmolVLMProcessor puts around an image.
=============================================================================*/

#ifndef EXPERIMENTAL_SMOLVLM2_PROCESSING_H
#define EXPERIMENTAL_SMOLVLM2_PROCESSING_H

#include "vai/utils/image-processor.h"
#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::smolvlm2 {


// preprocessor_config.json
struct ProcessorConfig
{
    uint32_t longestEdge = 2048;   // size.longest_edge, at most 4096 (HF caps it there)
    uint32_t viewSize = 512;       // max_image_size.longest_edge, the vision tower's input
    bool splitImage = true;        // do_image_splitting; off, an image is one view
};


// An image as the vision tower takes it: rows * cols tiles in reading order and
// then the whole image, or the whole image alone (rows and cols 0).
struct ImageViews
{
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<std::vector<float>> pixels;   // per view, [3, viewSize, viewSize] in [-1, 1]
};


namespace detail {

// _resize_output_size_rescale_to_max_len: {width, height} with the longer side at maxLen.
// Computed in doubles and truncated, as the Python does.
inline std::pair<uint32_t, uint32_t> rescaleToLongest(uint32_t width, uint32_t height, uint32_t maxLen)
{
    const double aspect = double(width) / height;
    if (width >= height)
    {
        uint32_t h = uint32_t(maxLen / aspect);
        return { maxLen, std::max(h + h % 2, 1u) };
    }
    uint32_t w = uint32_t(maxLen * aspect);
    return { std::max(w + w % 2, 1u), maxLen };
}

// resize_for_vision_encoder: both sides up to a multiple of unit.
inline std::pair<uint32_t, uint32_t> roundUpToTiles(uint32_t width, uint32_t height, uint32_t unit)
{
    auto up = [unit](uint32_t n) { return (n + unit - 1) / unit * unit; };
    const double aspect = double(width) / height;
    if (width >= height)
    {
        const uint32_t w = up(width);
        return { w, up(uint32_t(w / aspect)) };
    }
    const uint32_t h = up(height);
    return { up(uint32_t(h * aspect)), h };
}

}   // namespace detail


/////////////////////////////////////////////////////////////////////////////////////////
// processImage - an image file to the views the vision tower takes, in prompt order
//
// HF resizes in steps, each rounded to uint8, and each one starts from the last:
// the longer side to longestEdge, then both sides to whole tiles, then that image
// squashed to one view. The steps are chained here the same way.
/////////////////////////////////////////////////////////////////////////////////////////
inline ImageViews processImage(const std::string& path, const ProcessorConfig& cfg = {})
{
    using vai::utils::ImageProcessor;
    using vai::utils::Resize;
    constexpr Resize mode = Resize::LanczosAntialias;

    const uint32_t S = cfg.viewSize;
    ImageProcessor source(path);
    const auto [w, h] = detail::rescaleToLongest(source.outputWidth(), source.outputHeight(), cfg.longestEdge);
    source.resize({ w, h }, mode);

    ImageViews views;
    if (cfg.splitImage)
    {
        const auto [W, H] = detail::roundUpToTiles(w, h, S);
        source.resize({ W, H }, mode);

        if (W > S || H > S)
        {
            views.rows = H / S;
            views.cols = W / S;

            ImageProcessor tiled = source;
            const std::vector<float> chw = std::move(tiled).normalize(-1.0f, 1.0f).chw();
            for (uint32_t r = 0; r < views.rows; ++r)
                for (uint32_t c = 0; c < views.cols; ++c)
                {
                    std::vector<float> tile(size_t(3) * S * S);
                    auto out = tile.begin();
                    for (uint32_t ch = 0; ch < 3; ++ch)
                        for (uint32_t y = 0; y < S; ++y)
                            out = std::copy_n(
                                chw.begin() + ptrdiff_t(((size_t(ch) * H + size_t(r) * S + y) * W) + size_t(c) * S),
                                S,
                                out);
                    views.pixels.push_back(std::move(tile));
                }
        }
    }

    views.pixels.push_back(std::move(source).resize(S, mode).normalize(-1.0f, 1.0f).chw());
    return views;
}


/////////////////////////////////////////////////////////////////////////////////////////
// imagePrompt - the text an image stands for in the prompt
//
// A marker and tokensPerView <image> per view, as HF's processor expands <image>.
/////////////////////////////////////////////////////////////////////////////////////////
inline std::string imagePrompt(const ImageViews& views, uint32_t tokensPerView)
{
    const std::string fake = "<fake_token_around_image>";
    std::string tokens;
    for (uint32_t i = 0; i < tokensPerView; ++i)
        tokens += "<image>";

    std::string text;
    for (uint32_t r = 1; r <= views.rows; ++r)
    {
        for (uint32_t c = 1; c <= views.cols; ++c)
            text.append(fake)
                .append("<row_")
                .append(std::to_string(r))
                .append("_col_")
                .append(std::to_string(c))
                .append(">")
                .append(tokens);
        text += "\n";
    }
    if (views.rows)
        text += "\n";
    return text + fake + "<global-img>" + tokens + fake;
}


}   // namespace model::experimental::smolvlm2

#endif   // EXPERIMENTAL_SMOLVLM2_PROCESSING_H
