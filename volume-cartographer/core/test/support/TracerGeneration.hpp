#pragma once
// Stops a tracer() run at a known place, for tests of what a stopped growth keeps.
#include <functional>
#include <iostream>
#include <streambuf>
#include <string>
#include <utility>

namespace vc::test {

// Runs `action` on the tracer's thread inside the n-th generation of a run: after the checks that open the
// generation and before its first point, where the tracer prints "gen <g> processing".
class OnTracerGeneration : private std::streambuf
{
public:
    OnTracerGeneration(int n, std::function<void()> action)
        : _remaining(n), _action(std::move(action)), _cout(std::cout.rdbuf(this)) {}
    ~OnTracerGeneration() override { std::cout.rdbuf(_cout); }

private:
    int_type overflow(int_type c) override
    {
        if (traits_type::eq_int_type(c, traits_type::eof()))
            return traits_type::not_eof(c);
        const char character = traits_type::to_char_type(c);
        if (character == '\n')
            _line.clear();
        else
            _line += character;
        if (_line.starts_with("gen ") && _line.ends_with(" processing") && --_remaining == 0)
            _action();
        return _cout->sputc(character);
    }
    int sync() override { return _cout->pubsync(); }

    int _remaining;
    std::function<void()> _action;
    std::string _line;
    std::streambuf* _cout; // last: the constructor redirects std::cout here
};

} // namespace vc::test
