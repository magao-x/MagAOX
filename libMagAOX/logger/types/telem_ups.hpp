/** \file telem_ups.hpp
 * \brief UPS operating measurements with independent field availability.
 * \ingroup logger_types_files
 */
#ifndef logger_types_telem_ups_hpp
#define logger_types_telem_ups_hpp

#include <array>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include <mx/math/floatUtils.hpp>

#include "generated/telem_ups_generated.h"
#include "flatbuffer_log.hpp"

namespace MagAOX
{
namespace logger
{

/// Current UPS operating measurements and query outcome.
/** \ingroup logger_types */
struct telem_ups : public flatbuffer_log
{
    /// Unique logger event code.
    static constexpr flatlogs::eventCodeT eventCode = eventCodes::TELEM_UPS;

    /// Default telemetry priority.
    static constexpr flatlogs::logPrioT defaultLevel = flatlogs::logPrio::LOG_TELEM;

    /// Most recent record time maintained by the telemetry scheduler.
    static timespec lastRecord;

    /// Number of numeric fields in the measurement inventory.
    static constexpr size_t metricCount = 13;

    /// One current sample; a failed poll contains only its error.
    struct sampleT
    {
        std::string m_status;                ///< Canonical NUT status tokens, empty when unavailable.
        std::string m_alarm;                 ///< Current NUT alarm text, when supplied.
        std::string m_inputQuality;          ///< Current input quality, when supplied.
        std::string m_batteryLifetimeStatus; ///< Battery lifetime assessment, when supplied.
        std::string m_selfTestResult;        ///< Last reported self-test result, when supplied.
        std::string m_error;                 ///< Reason the current poll is unavailable.

        std::array<std::optional<double>, metricCount> m_values{}; ///< Measurements in metric inventory order.

        /// Check for changes that need a record before the next periodic sample.
        bool changed( const sampleT &previous /**< [in] prior poll sample */ ) const;
    };

    /// Numeric field mapping shared by polling, serialization and display.
    struct metricT
    {
        std::string_view m_member;                                       ///< FlatBuffers and logger member name.
        std::string_view m_key;                                          ///< NUT variable name.
        std::string_view m_unit;                                         ///< Measurement unit for display.
        double           m_min;                                          ///< Inclusive minimum accepted value.
        double           m_max;                                          ///< Inclusive maximum accepted value.
        flatbuffers::Optional<double> ( Telem_ups_fb::*m_read )() const; ///< Read the optional scalar.
        void ( Telem_ups_fbBuilder::*m_add )( double );                  ///< Set the present scalar.
        double ( *m_accessor )( void * );                                ///< Metadata accessor with a NaN for absence.

        /// Check that a reported value is finite and within its measurement range.
        bool valid( double value /**< [in] reported measurement */ ) const;
    };

    /// Measurements and their NUT mappings in storage order.
    static const std::array<metricT, metricCount> metrics;

    /// Serialized UPS sample.
    struct messageT : public fbMessage
    {
        /// Write the current sample and its available measurements.
        explicit messageT( const sampleT &sample /**< [in] current poll result */ );
    };

    /// Verify a serialized sample and the consistency of its availability.
    static bool verify( flatlogs::bufferPtrT &buffer /**< [in] complete log buffer */,
                        flatlogs::msgLenT     len /**< [in] serialized payload length */ );

    /// Format available measurements with units or report the failed poll.
    static std::string msgString( void             *buffer /**< [in] serialized payload */,
                                  flatlogs::msgLenT len /**< [in] unused serialized payload length */ );

    /// Get the metadata accessor for a supported member.
    static logMetaDetail getAccessor( const std::string &member /**< [in] FlatBuffers member name */ );

  private:
    /// Read an optional numeric member for metadata queries.
    template <auto read>
    static double numeric( void *buffer /**< [in] serialized payload */ );

    /// Read an optional text member for metadata queries.
    template <auto read>
    static std::string string( void *buffer /**< [in] serialized payload */ );

    /// Describe a numeric field with its schema methods and valid range.
    template <auto read, auto add>
    static constexpr metricT
    metric( std::string_view member /**< [in] FlatBuffers member name */,
            std::string_view key /**< [in] NUT variable name */,
            std::string_view unit /**< [in] measurement unit */,
            double           min = 0 /**< [in] inclusive lower bound */,
            double           max = std::numeric_limits<double>::max() /**< [in] inclusive upper bound */ );
};

template <auto read>
inline double telem_ups::numeric( void *buffer )
{
    return ( GetTelem_ups_fb( buffer )->*read )().value_or( std::numeric_limits<double>::quiet_NaN() );
}

template <auto read>
inline std::string telem_ups::string( void *buffer )
{
    return flatbuffers::GetString( ( GetTelem_ups_fb( buffer )->*read )() );
}

template <auto read, auto add>
inline constexpr telem_ups::metricT
telem_ups::metric( std::string_view member, std::string_view key, std::string_view unit, double min, double max )
{
    return { member, key, unit, min, max, read, add, &numeric<read> };
}

inline const std::array<telem_ups::metricT, telem_ups::metricCount> telem_ups::metrics{
    metric<&Telem_ups_fb::battery_charge, &Telem_ups_fbBuilder::add_battery_charge>(
        "battery_charge", "battery.charge", "%", 0, 100 ),
    metric<&Telem_ups_fb::battery_runtime, &Telem_ups_fbBuilder::add_battery_runtime>(
        "battery_runtime", "battery.runtime", "s" ),
    metric<&Telem_ups_fb::battery_voltage, &Telem_ups_fbBuilder::add_battery_voltage>(
        "battery_voltage", "battery.voltage", "V" ),
    metric<&Telem_ups_fb::battery_temperature, &Telem_ups_fbBuilder::add_battery_temperature>(
        "battery_temperature", "battery.temperature", "C", -273.15 ),
    metric<&Telem_ups_fb::load, &Telem_ups_fbBuilder::add_load>( "load", "ups.load", "%" ),
    metric<&Telem_ups_fb::real_power, &Telem_ups_fbBuilder::add_real_power>( "real_power", "ups.realpower", "W" ),
    metric<&Telem_ups_fb::apparent_power, &Telem_ups_fbBuilder::add_apparent_power>(
        "apparent_power", "ups.power", "VA" ),
    metric<&Telem_ups_fb::temperature, &Telem_ups_fbBuilder::add_temperature>(
        "temperature", "ups.temperature", "C", -273.15 ),
    metric<&Telem_ups_fb::input_voltage, &Telem_ups_fbBuilder::add_input_voltage>(
        "input_voltage", "input.voltage", "V" ),
    metric<&Telem_ups_fb::input_frequency, &Telem_ups_fbBuilder::add_input_frequency>(
        "input_frequency", "input.frequency", "Hz" ),
    metric<&Telem_ups_fb::output_voltage, &Telem_ups_fbBuilder::add_output_voltage>(
        "output_voltage", "output.voltage", "V" ),
    metric<&Telem_ups_fb::output_frequency, &Telem_ups_fbBuilder::add_output_frequency>(
        "output_frequency", "output.frequency", "Hz" ),
    metric<&Telem_ups_fb::output_current, &Telem_ups_fbBuilder::add_output_current>(
        "output_current", "output.current", "A" ),
};

inline bool telem_ups::metricT::valid( double value ) const
{
    return mx::math::isFinite( value ) && value >= m_min && value <= m_max;
}

inline bool telem_ups::sampleT::changed( const sampleT &previous ) const
{
    if( m_status != previous.m_status || m_alarm != previous.m_alarm ||
        m_inputQuality.empty() != previous.m_inputQuality.empty() ||
        m_batteryLifetimeStatus.empty() != previous.m_batteryLifetimeStatus.empty() ||
        m_selfTestResult.empty() != previous.m_selfTestResult.empty() )
    {
        return true;
    }

    for( size_t i = 0; i < m_values.size(); ++i )
    {
        if( m_values[i].has_value() != previous.m_values[i].has_value() )
        {
            return true;
        }
    }

    return false;
}

inline telem_ups::messageT::messageT( const sampleT &sample )
{
    const auto status                = builder.CreateString( sample.m_status );
    const auto alarm                 = builder.CreateString( sample.m_alarm );
    const auto inputQuality          = builder.CreateString( sample.m_inputQuality );
    const auto batteryLifetimeStatus = builder.CreateString( sample.m_batteryLifetimeStatus );
    const auto selfTestResult        = builder.CreateString( sample.m_selfTestResult );
    const auto error                 = builder.CreateString( sample.m_error );

    Telem_ups_fbBuilder record( builder );
    record.add_status( status );
    record.add_alarm( alarm );
    record.add_input_quality( inputQuality );
    record.add_battery_lifetime_status( batteryLifetimeStatus );
    record.add_self_test_result( selfTestResult );
    record.add_error( error );

    for( size_t i = 0; i < metrics.size(); ++i )
    {
        if( sample.m_values[i] )
        {
            ( record.*metrics[i].m_add )( *sample.m_values[i] );
        }
    }

    builder.Finish( record.Finish() );
}

inline bool telem_ups::verify( flatlogs::bufferPtrT &buffer, flatlogs::msgLenT len )
{
    const auto           *payload = static_cast<const uint8_t *>( flatlogs::logHeader::messageBuffer( buffer ) );
    flatbuffers::Verifier verifier( payload, len );

    if( !VerifyTelem_ups_fbBuffer( verifier ) )
    {
        return false;
    }

    const auto *record    = GetTelem_ups_fb( payload );
    const bool  available = !flatbuffers::GetStringView( record->status() ).empty();
    const bool  failed    = !flatbuffers::GetStringView( record->error() ).empty();

    if( available == failed ||
        ( !available && ( !flatbuffers::GetStringView( record->alarm() ).empty() ||
                          !flatbuffers::GetStringView( record->input_quality() ).empty() ||
                          !flatbuffers::GetStringView( record->battery_lifetime_status() ).empty() ||
                          !flatbuffers::GetStringView( record->self_test_result() ).empty() ) ) )
    {
        return false;
    }

    for( const auto &field : metrics )
    {
        const auto value = ( record->*field.m_read )();

        if( value && ( !available || !field.valid( *value ) ) )
        {
            return false;
        }
    }

    return true;
}

inline std::string telem_ups::msgString( void *buffer, flatlogs::msgLenT )
{
    const auto *record = GetTelem_ups_fb( buffer );
    const auto  error  = flatbuffers::GetStringView( record->error() );

    if( !error.empty() )
    {
        return "[ups] unavailable (" + std::string( error ) + ')';
    }

    std::ostringstream out;
    out << "[ups] " << flatbuffers::GetStringView( record->status() );

    for( const auto &[key, value] : {
             std::pair{ "ups.alarm", record->alarm() },
             std::pair{ "input.quality", record->input_quality() },
             std::pair{ "battery.lifetime.status", record->battery_lifetime_status() },
             std::pair{ "ups.test.result", record->self_test_result() },
         } )
    {
        if( !flatbuffers::GetStringView( value ).empty() )
        {
            out << ' ' << key << "=\"" << value->string_view() << '"';
        }
    }

    for( const auto &field : metrics )
    {
        if( const auto value = ( record->*field.m_read )() )
        {
            out << ' ' << field.m_key << '=' << *value << ' ' << field.m_unit;
        }
    }

    return out.str();
}

inline logMetaDetail telem_ups::getAccessor( const std::string &member )
{
    for( const auto &field : metrics )
    {
        if( field.m_member == member )
        {
            return { "UPS " + member,
                     std::string( field.m_key ) + " [" + std::string( field.m_unit ) + "]",
                     logMeta::valTypes::Double,
                     logMeta::metaTypes::State,
                     reinterpret_cast<void *>( field.m_accessor ),
                     true };
        }
    }

    for( const auto &[name, read] : {
             std::pair{ "status", &string<&Telem_ups_fb::status> },
             std::pair{ "alarm", &string<&Telem_ups_fb::alarm> },
             std::pair{ "input_quality", &string<&Telem_ups_fb::input_quality> },
             std::pair{ "battery_lifetime_status", &string<&Telem_ups_fb::battery_lifetime_status> },
             std::pair{ "self_test_result", &string<&Telem_ups_fb::self_test_result> },
             std::pair{ "error", &string<&Telem_ups_fb::error> },
         } )
    {
        if( member == name )
        {
            return { "UPS " + member,
                     logMeta::valTypes::String,
                     logMeta::metaTypes::State,
                     reinterpret_cast<void *>( read ),
                     true };
        }
    }

    return {};
}

} // namespace logger
} // namespace MagAOX

#endif // logger_types_telem_ups_hpp
