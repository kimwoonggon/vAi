/*=============================================================================
  Written by   (contributor)
  Test         SAM 3's CLIP tokenizer — vai::utils::Tokenizer's ids against
               Hugging Face tokenizers', exactly.
               Usage: test-sam3-tokenizer <tokenizer.json> <cases file>
  Cases        written by tokenizer-reference.py; one case per line:
                 <UTF-8 text as hex> TAB <expected ids, space-separated>
               The ids are the full encode, the post-processor's BOS 49406 and
               EOS 49407 included, before Sam3Processor pads them to 32 with
               49407. Lines starting with # are comments.
  Assets       tokenizer.json from huggingface.co/facebook/sam3
  Exit         0 when every case matches, 1 otherwise (or on a bad input).
=============================================================================*/

#include "vai/utils/tokenizer.h"
#include <cstdio>
#include <exception>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>


namespace {


bool parseHex(const std::string& hex, std::string& out)
{
    auto nibble = [](char c) {
        if (c >= '0' && c <= '9')
            return c - '0';
        if (c >= 'a' && c <= 'f')
            return c - 'a' + 10;
        if (c >= 'A' && c <= 'F')
            return c - 'A' + 10;
        return -1;
    };
    if (hex.size() % 2 != 0)
        return false;
    out.clear();
    for (size_t i = 0; i < hex.size(); i += 2)
    {
        const int hi = nibble(hex[i]), lo = nibble(hex[i + 1]);
        if (hi < 0 || lo < 0)
            return false;
        out += char(hi * 16 + lo);
    }
    return true;
}

std::string joinIds(const std::vector<int>& ids)
{
    std::string s;
    for (size_t i = 0; i < ids.size(); ++i)
        s += (i ? " " : "") + std::to_string(ids[i]);
    return s;
}

// Printable form of the input for the report: non-ASCII and control bytes as \xNN.
std::string escape(const std::string& text)
{
    std::string s;
    for (unsigned char c : text)
    {
        if (c >= 0x20 && c < 0x7F && c != '\\')
        {
            s += char(c);
            continue;
        }
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\x%02X", c);
        s += buf;
    }
    return s;
}


}   // namespace


int main(int argc, char** argv)
{
    if (argc != 3)
    {
        std::fprintf(stderr, "Usage: %s <tokenizer.json> <cases file>\n", argv[0]);
        return 1;
    }

    try
    {
        const vai::utils::Tokenizer tokenizer(argv[1]);

        std::ifstream cases(argv[2], std::ios::binary);
        if (!cases.is_open())
        {
            std::fprintf(stderr, "cannot open %s\n", argv[2]);
            return 1;
        }

        int total = 0, failed = 0, lineNo = 0;
        std::string line;
        while (std::getline(cases, line))
        {
            ++lineNo;
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            if (line.empty() || line[0] == '#')
                continue;

            const size_t tab = line.find('\t');
            std::string text;
            if (tab == std::string::npos || !parseHex(line.substr(0, tab), text))
            {
                std::fprintf(stderr, "%s:%d: malformed case\n", argv[2], lineNo);
                return 1;
            }

            std::vector<int> expected;
            std::istringstream idStream(line.substr(tab + 1));
            for (int id; idStream >> id;)
                expected.push_back(id);
            if (!idStream.eof())
            {
                std::fprintf(stderr, "%s:%d: malformed ids\n", argv[2], lineNo);
                return 1;
            }

            // Special-token strings in the prompt are matched as such, as the
            // reference does; the post-processor adds BOS / EOS around the rest.
            const std::vector<int> got = tokenizer.encode(text, /*addSpecial*/ true);

            ++total;
            if (got != expected)
            {
                ++failed;
                std::printf(
                    "FAIL line %d \"%s\"\n  expected %s\n  got      %s\n",
                    lineNo,
                    escape(text).c_str(),
                    joinIds(expected).c_str(),
                    joinIds(got).c_str());
            }
        }

        if (total == 0)
        {
            std::fprintf(stderr, "%s holds no cases\n", argv[2]);
            return 1;
        }
        std::printf(
            "%s: %d / %d cases match%s\n", failed ? "FAILED" : "PASSED", total - failed, total, failed ? "" : " exactly");
        return failed ? 1 : 0;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
