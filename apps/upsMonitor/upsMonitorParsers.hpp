/** \file upsMonitorParsers.hpp
 * \brief Parse observations from the read-only NUT client.
 */
#ifndef app_upsMonitorParsers_hpp
#define app_upsMonitorParsers_hpp

#include <charconv>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <string_view>

#include "../../libMagAOX/libMagAOX.hpp"
#include "../../libMagAOX/sys/boundedCommand.hpp"

namespace MagAOX
{
namespace app
{
namespace upsMonitorDetail
{

/// NUT variable names and values backed by the command output.
using variablesT = std::map<std::string_view, std::string_view>;

/// Whitespace admitted within a NUT response line.
inline constexpr std::string_view spaces{ " \t\r\f\v" };

/// Discard the surrounding whitespace of a variable name or value.
inline std::string_view trim( std::string_view text /**< [in] text to trim */ )
{
    const auto first = text.find_first_not_of( spaces );

    if( first == text.npos )
    {
        return {};
    }

    return text.substr( first, text.find_last_not_of( spaces ) - first + 1 );
}

/// Split stdout into variables; repeated names have ambiguous values.
inline variablesT parseVariables( std::string_view text /**< [in] full upsc standard output */ )
{
    variablesT                 variables;
    constexpr std::string_view keyChars{ "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" };

    while( !text.empty() )
    {
        const auto end  = text.find( '\n' );
        const auto line = text.substr( 0, end );
        text.remove_prefix( end == text.npos ? text.size() : end + 1 );

        const auto split = line.find( ':' );

        if( split == line.npos )
        {
            continue;
        }

        const auto key = trim( line.substr( 0, split ) );

        if( key.empty() || key.find_first_not_of( keyChars ) != key.npos )
        {
            continue;
        }

        auto [it, inserted] = variables.try_emplace( key, trim( line.substr( split + 1 ) ) );

        if( !inserted )
        {
            it->second = {};
        }
    }

    return variables;
}

/// Read a variable or return an empty value when it is unavailable.
inline std::string_view value( const variablesT &variables /**< [in] parsed upsc output */,
                               std::string_view  key /**< [in] NUT variable name */ )
{
    const auto it = variables.find( key );
    return it == variables.end() ? std::string_view{} : it->second;
}

/// Split NUT status into distinct tokens while retaining vendor-specific flags.
inline std::set<std::string_view> statusTokens( std::string_view text /**< [in] reported NUT status */ )
{
    std::set<std::string_view> tokens;
    text = trim( text );

    while( !text.empty() )
    {
        const auto end   = text.find_first_of( spaces );
        const auto token = text.substr( 0, end );

        for( unsigned char ch : token )
        {
            if( ch < 0x21 || ch == 0x7f )
            {
                return {};
            }
        }

        tokens.insert( token );

        if( end == text.npos )
        {
            break;
        }

        text = trim( text.substr( end ) );
    }

    return tokens;
}

/// Explain a failed upsc command using only its exit result and final stderr line.
inline std::string commandError( const sys::boundedCommand::result &result /**< [in] command outcome */ )
{
    using status = sys::boundedCommand::status;
    std::string reason;

    switch( result.m_status )
    {
    case status::success:
        return {};
    case status::spawnError:
        reason = "could not start upsc";
        break;
    case status::exitError:
        reason = "upsc exit " + std::to_string( result.m_exitCode );
        break;
    case status::signalError:
        reason = "upsc signal " + std::to_string( result.m_exitCode );
        break;
    case status::timeout:
        return "upsc timed out";
    case status::outputLimit:
        return "upsc exceeded the capture limit";
    case status::ioError:
        reason = "upsc I/O error";
        break;
    case status::busy:
        return "waiting for previous upsc process to exit";
    }

    std::string_view tail = result.m_error;
    const auto       last = tail.find_last_not_of( " \t\r\n" );

    if( last != tail.npos )
    {
        tail = tail.substr( 0, last + 1 );
        tail = trim( tail.substr( tail.rfind( '\n' ) + 1 ) ).substr( 0, 240 );
        reason += ": ";
        reason += tail;
    }

    return reason;
}

/// Parse an optional finite measurement within the field's physical range.
inline std::optional<double> measurement( std::string_view                  text /**< [in] NUT variable value */,
                                          const logger::telem_ups::metricT &metric /**< [in] field limits */ )
{
    if( text.empty() )
    {
        return {};
    }

    double     number{};
    const auto end          = text.data() + text.size();
    const auto [ptr, error] = std::from_chars( text.data(), end, number );

    if( error != std::errc{} || ptr != end || !metric.valid( number ) )
    {
        return {};
    }

    return number;
}

/// Parse the optional unsigned cumulative transfer count.
inline std::optional<uint64_t> transferCount( std::string_view text /**< [in] NUT transfer counter value */ )
{
    if( text.empty() )
    {
        return {};
    }

    uint64_t   count{};
    const auto end          = text.data() + text.size();
    const auto [ptr, error] = std::from_chars( text.data(), end, count );

    if( error != std::errc{} || ptr != end )
    {
        return {};
    }

    return count;
}

/// Construct the current sample from stdout and its canonical status tokens.
inline logger::telem_ups::sampleT sample( const variablesT &variables /**< [in] parsed command output */,
                                          const std::set<std::string_view> &tokens /**< [in] usable status tokens */ )
{
    logger::telem_ups::sampleT result;
    result.m_alarm                 = value( variables, "ups.alarm" );
    result.m_inputQuality          = value( variables, "input.quality" );
    result.m_batteryLifetimeStatus = value( variables, "battery.lifetime.status" );
    result.m_selfTestResult        = value( variables, "ups.test.result" );

    for( const auto token : tokens )
    {
        if( !result.m_status.empty() )
        {
            result.m_status += ' ';
        }

        result.m_status += token;
    }

    const auto &metrics = logger::telem_ups::metrics;

    for( size_t i = 0; i < metrics.size(); ++i )
    {
        result.m_values[i] = measurement( value( variables, metrics[i].m_key ), metrics[i] );
    }

    return result;
}

} // namespace upsMonitorDetail
} // namespace app
} // namespace MagAOX

#endif // app_upsMonitorParsers_hpp
