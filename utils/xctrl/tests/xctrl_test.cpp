/** \file xctrl_test.cpp
 * \brief Catch2 tests for xctrl, the systemd process control utility
 *
 * \ingroup xctrl_unit_test
 */

#include "../../../tests/catch2/catch.hpp"

#include "../xctrl.hpp"

/** \defgroup xctrl_unit_test xctrl Unit Tests
 * \brief Unit tests for the xctrl utility.
 *
 * \ingroup application_unit_test
 */

namespace libXWCTest
{

/// Namespace for `xctrl` unit tests.
/** \ingroup xctrl_unit_test
 */
namespace xctrlTest
{

using namespace xctrl;

/// Proclist lines become apps with their prefixes; comments are skipped and bad lines reported.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl parses proclists", "[xctrl]" )
{
    std::istringstream in( "# comment\n"
                           "isICC  xindiserver\n"
                           "\n"
                           "  camsci1-dark   shmimIntegrator\n"
                           "-quiet  someExec\n"
                           "-camsci-1  someExec\n"
                           "#!off  someExec\n"
                           "#commented  someExec\n"
                           "name exec extra\n"
                           "x:bad  someExec\n"
                           "camsci1-dark  shmimIntegrator\n"
                           "ok  ../evil\n" );
    proclist           pl = parseProclist( in );

    REQUIRE( pl.apps.size() == 4 );
    REQUIRE( pl.apps[0].name == "isICC" );
    REQUIRE( pl.apps[0].isServer() );
    REQUIRE( pl.apps[1].name == "camsci1-dark" );
    REQUIRE( pl.apps[1].line == 4 );
    REQUIRE( pl.apps[1].notifies() );
    REQUIRE( pl.apps[2].name == "quiet" );
    REQUIRE( !pl.apps[2].notifies() );
    REQUIRE( pl.apps[3].name == "camsci-1" );
    REQUIRE( pl.apps[3].prefix == "-" );
    REQUIRE( !pl.apps[3].notifies() );

    // three tokens, unknown prefix, duplicate, path in the executable
    REQUIRE( pl.errors.size() == 4 );

    // the disabled process; a # line is a comment
    REQUIRE( pl.disabled.size() == 1 );
    REQUIRE( pl.disabled[0].name == "off" );
}

/// #! makes a disabled process, any other # line a comment; #! lines that are not processes are reported.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl keeps disabled proclist processes", "[xctrl]" )
{
    std::istringstream in( "##process-ID   Executable\n"
                           "# Processes for the MagAO-X ICC\n"
                           "##### camflowfs\n"
                           "#!camsci1  picamCtrl\n"
                           "#!  camsci2  picamCtrl\n"
                           "  #! camsci4 picamCtrl\n"
                           "#!-quietapp  someExec\n"
                           "#camsci_old  camsci\n"
                           "#-camsci_old2  camsci\n"
                           "# camsci_old3  camsci\n"
                           "#!Processes for the MagAO-X ICC\n"
                           "#!==========  ==========\n"
                           "camsci3  picamCtrl\n"
                           "#!camsci3  picamCtrl\n"
                           "#!camsci1  otherExec\n" );
    proclist           pl = parseProclist( in );

    REQUIRE( pl.errors.empty() );
    REQUIRE( pl.apps.size() == 1 );
    REQUIRE( pl.apps[0].name == "camsci3" );

    // #!name and #! name are the same; an active line and the first disabled line win; # lines are comments
    std::vector<std::string> names;
    for( const auto &d : pl.disabled )
    {
        names.push_back( d.name );
    }
    REQUIRE( names == std::vector<std::string>{ "camsci1", "camsci2", "camsci4", "quietapp" } );
    REQUIRE( pl.disabled[1].exec == "picamCtrl" );
    REQUIRE( pl.disabled[3].prefix == "-" );

    // #! lines that are not processes
    REQUIRE( pl.warnings.size() == 2 );
}

/// systemd time spans, as systemctl show prints them, convert to seconds.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl reads systemd time spans", "[xctrl]" )
{
    REQUIRE( timespanSeconds( "10s" ) == 10 );
    REQUIRE( timespanSeconds( "20" ) == 20 );
    REQUIRE( timespanSeconds( "2.5" ) == 2.5 );
    REQUIRE( timespanSeconds( "1min 30s" ) == 90 );
    REQUIRE( timespanSeconds( "500ms" ) == 0.5 );
    REQUIRE( timespanSeconds( "2h" ) == 7200 );
    REQUIRE( timespanSeconds( "0" ) == 0 );
    REQUIRE( timespanSeconds( "infinity" ) > 1e17 );
    REQUIRE( timespanSeconds( "" ) == -1 );
    REQUIRE( timespanSeconds( "ten" ) == -1 );
}

/// Configuration files parse into section.key values with quotes and arrays unwrapped.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl reads MagAO-X and TOML configuration", "[xctrl]" )
{
    std::istringstream in( "top = 1\n"
                           "[systemd]\n"
                           "timeouts = [20, 30]  # comment\n"
                           "killSignal = \"SIGINT\"\n"
                           "restart='on-failure'\n" );
    confMap            c = parseConf( in );

    REQUIRE( c["top"] == "1" );
    REQUIRE( c["systemd.timeouts"] == "20, 30" );
    REQUIRE( c["systemd.killSignal"] == "SIGINT" );
    REQUIRE( c["systemd.restart"] == "on-failure" );
}

/// App [systemd] settings become systemd directives, if allowed; any other is ignored with a warning.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl maps app configuration to systemd directives", "[xctrl]" )
{
    appEntry app;
    app.name = "cam";
    app.exec = "camCtrl";
    std::vector<std::string> warnings;

    // an allow list as /etc/magaox/systemd-directives.local.txt has it: comments, and a name that is not one, skipped
    std::istringstream al(
        "# timing\nWatchdogSec\nTimeoutStartSec\nRestart\nStartLimitBurst\nKillSignal\n\n"
        "RuntimeMaxSec   # stop after\nOnFailure\nFooSec\nCPUAffinity\nExecStartPre\nUser\nbad-name\n" );
    allowList allow = parseAllowList( al );
    REQUIRE( allow.size() == 11 );
    REQUIRE( allow.count( "RuntimeMaxSec" ) );
    REQUIRE( !allow.count( "bad-name" ) );

    // a few lines of systemd --dump-configuration-items
    directiveSections sections = parseDirectiveDump(
        "[Unit]\nOnFailure=UNIT [...]\nStartLimitBurst=UNSIGNED\n"
        "[Service]\nRuntimeMaxSec=SECONDS\nStartLimitBurst=UNSIGNED\nWatchdogSec=SECONDS\n"
        "TimeoutStartSec=SECONDS\nRestart=RESTART\nKillSignal=SIGNAL\nCPUAffinity=CPUAFFINITY\n"
        "ExecStartPre=PATH [ARGUMENT [...]]\nUser=STRING\nNice=NICE\n[Socket]\nListenStream=SOCKET\n" );
    REQUIRE( sections.size() == 11 );
    REQUIRE( sections["OnFailure"] );
    REQUIRE( sections["StartLimitBurst"] ); // [Unit], listed first
    REQUIRE( !sections["RuntimeMaxSec"] );
    REQUIRE( !sections.count( "ListenStream" ) );

    SECTION( "[systemd] settings become directives, their values as given, for systemd to check" )
    {
        directiveMap d;
        systemdSettings( d,
                         warnings,
                         { { "systemd.watchdogSec", "500ms" },
                           { "systemd.cpuaffinity", "6" },
                           { "systemd.TimeoutStartSec", "2min" },
                           { "systemd.restart", "on-failure" },
                           { "systemd.killSignal", "SIGABRT" },
                           { "systemd.startLimitBurst", "3" } },
                         "cam",
                         allow,
                         sections );
        REQUIRE( warnings.empty() );
        REQUIRE( d["WatchdogSec"] == "500ms" );
        REQUIRE( d["TimeoutStartSec"] == "2min" );
        REQUIRE( d["Restart"] == "on-failure" );
        REQUIRE( d["KillSignal"] == "SIGABRT" );
        REQUIRE( d["StartLimitBurst"] == "3" );
        REQUIRE( d["CPUAffinity"] == "6" ); // any case, as systemd spells it
    }

    SECTION( "keys not allowed, not in systemd, repeated, or with control characters are ignored" )
    {
        directiveMap d;
        systemdSettings( d,
                         warnings,
                         { { "systemd.runtimeMaxSec", "20" },
                           { "systemd.OnFailure", "notify@%n.service" },
                           { "systemd.WatchdogSec", "30" },
                           { "systemd.runtimemaxsec", "20" },
                           { "systemd.execStartPre", "+/bin/sh" },
                           { "systemd.user", "root" },
                           { "systemd.fooSec", "5" },
                           { "systemd.nice", "5" },
                           { "systemd.timeoutStartSec", "5\nExecStartPre=/bin/evil" },
                           { "systemd.watchdogSec", "x" } },
                         "cam",
                         allow,
                         sections );
        REQUIRE( d["RuntimeMaxSec"] == "20" );
        REQUIRE( d["OnFailure"] == "notify@%n.service" );
        REQUIRE( d["WatchdogSec"] == "30" );
        // nothing is refused for what it does: an allowed ExecStartPre or User is the allow list's choice
        REQUIRE( d["ExecStartPre"] == "+/bin/sh" );
        REQUIRE( d["User"] == "root" );
        REQUIRE( d.size() == 5 );

        // a typo and Nice not in the allow list, FooSec not in systemd, a newline, WatchdogSec twice
        REQUIRE( warnings.size() == 5 );
        auto has = [&]( const std::string &text )
        {
            return std::any_of( warnings.begin(),
                                warnings.end(),
                                [&]( const std::string &w ) { return w.find( text ) != std::string::npos; } );
        };
        REQUIRE( has( "[systemd] nice directive for cam not in systemd-directives allow list; ignoring directive" ) );
        REQUIRE(
            has( "[systemd] fooSec directive for cam does not exist on this version of systemd; ignoring directive" ) );
        REQUIRE( has( "for cam is an invalid value; ignoring directive" ) );

        // written in their sections, Type first, then by name
        std::ostringstream unit, service;
        d.erase( "ExecStartPre" );
        d.erase( "User" );
        appendDirectives( unit, d, true, sections );
        appendDirectives( service,
                          directiveMap{ { "WatchdogSec", "30" }, { "RuntimeMaxSec", "20" }, { "Type", "simple" } },
                          false,
                          sections );
        REQUIRE( unit.str() == "OnFailure=notify@%n.service\n" );
        REQUIRE( service.str() == "Type=simple\nRuntimeMaxSec=20\nWatchdogSec=30\n" );
    }

    SECTION( "an app's settings replace the role's, with nothing hard-coded" )
    {
        directiveMap role{ { "WatchdogSec", "10" }, { "Restart", "always" }, { "CPUAffinity", "0-3" } };
        directiveMap d = appDirectives( app, { { "WatchdogSec", "20" }, { "CPUAffinity", "6" } }, role );
        REQUIRE( d.size() == 3 );
        REQUIRE( d["WatchdogSec"] == "20" );
        REQUIRE( d["CPUAffinity"] == "6" );
        REQUIRE( d["Restart"] == "always" );
        REQUIRE( appDirectives( app, {}, {} ).empty() );
    }

    SECTION( "apps that do not notify are simple services without a watchdog" )
    {
        app.prefix     = "-";
        directiveMap d = appDirectives( app, { { "WatchdogSec", "20" } }, { { "WatchdogSec", "10" } } );
        REQUIRE( d["Type"] == "simple" );
        REQUIRE( d["WatchdogSec"] == "0" );
    }
}

/// systemd's verdicts on values, from systemd-analyze verify, are matched to the lines of the unit checked.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl reads systemd-analyze verify output", "[xctrl]" )
{
    std::string path = "/tmp/xctrl.AbC123/xctrl-check.service";
    auto        bad  = parseVerify( path + ":2: Failed to parse unsigned value, ignoring: ten\n" + path +
                                ":6: Failed to parse sec value, ignoring: ten\n"
                                        "/other/x.service:3: Failed to parse sec value, ignoring: ten\n" +
                                path +
                                ":7: Some notice about the unit\n"
                                        "Unit nosuch.service not found.\n",
                            path );
    REQUIRE( bad.size() == 2 );
    REQUIRE( bad[2] == "Failed to parse unsigned value, ignoring: ten" );
    REQUIRE( bad[6] == "Failed to parse sec value, ignoring: ten" );
}

/// A site's override adds directives under [allowed] and removes them under [disallowed].
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl applies the allow list override", "[xctrl]" )
{
    std::istringstream def( "# defaults\nWatchdogSec\nMemoryMax\nNice\n" );
    allowList          defaults = parseAllowList( def );

    std::istringstream lo( "# header\nStrayLine\n\n[allowed]\nLimitRTPRIO   # real-time\nWatchdogSec\nTasksMax\n"
                           "\n[disallowed]\nMemoryMax\nTasksMax\nnot-a-name\n" );
    allowOverride      o = parseAllowOverride( lo );
    REQUIRE( o.allowed.size() == 3 );
    REQUIRE( o.disallowed.size() == 2 );
    REQUIRE( o.warnings.size() == 2 ); // StrayLine before any section, not-a-name
    REQUIRE( o.warnings[0].find( "line 2, StrayLine" ) != std::string::npos );

    // defaults plus [allowed], minus [disallowed]: in both is nothing special, and [disallowed] wins
    allowList allow = applyOverride( defaults, o );
    REQUIRE( allow == allowList{ "LimitRTPRIO", "Nice", "WatchdogSec" } );

    // entries in any case are spelled as systemd spells them, before the override applies
    directiveSections sections = parseDirectiveDump( "[Service]\nRuntimeMaxSec=SECONDS\nCPUAffinity=CPUAFFINITY\n" );
    REQUIRE( canonicalDirectives( { "runtimemaxsec", "cpuAffinity", "FooSec" }, sections ) ==
             allowList{ "CPUAffinity", "FooSec", "RuntimeMaxSec" } );
    allowOverride lower;
    lower.disallowed = canonicalDirectives( { "runtimeMaxSec" }, sections );
    REQUIRE( applyOverride( canonicalDirectives( { "RuntimeMaxSec", "CPUAffinity" }, sections ), lower ) ==
             allowList{ "CPUAffinity" } );

    // an empty override, as make install writes it, changes nothing
    std::istringstream empty( "# header\n\n[allowed]\n\n[disallowed]\n" );
    REQUIRE( applyOverride( defaults, parseAllowOverride( empty ) ) == defaults );
}

/// Unit names use the role in lower case and map back to app names.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl names units by role", "[xctrl]" )
{
    unitNames u( "ICC" );
    REQUIRE( u.templ() == "magaox-icc-app@.service" );
    REQUIRE( u.target() == "magaox-icc.target" );
    REQUIRE( u.instance( "camsci1-dark" ) == "magaox-icc-app@camsci1-dark.service" );
    REQUIRE( u.appName( "magaox-icc-app@camsci1-dark.service" ) == "camsci1-dark" );
    REQUIRE( u.appName( "magaox-rtc-app@camwfs.service" ) == "" );
    REQUIRE( u.appName( "magaox-icc-app@.service" ) == "" );
}

/// Generated units carry what xctrl needs, the app command, its settings and the INDI server ordering.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl generates the template and drop-ins", "[xctrl]" )
{
    unitNames u( "ICC" );

    std::string t = templateUnit( u, "/etc/magaox-icc/environment" );
    REQUIRE( t.find( "Type=notify\n" ) != std::string::npos );
    // no settings: magaox.conf's go into each drop-in, and systemd's defaults apply to any not set
    REQUIRE( t.find( "Restart" ) == std::string::npos );
    REQUIRE( t.find( "WatchdogSec" ) == std::string::npos );
    REQUIRE( t.find( "User=xsup\n" ) != std::string::npos );
    REQUIRE( t.find( "WantedBy=magaox-icc.target\n" ) != std::string::npos );
    REQUIRE( t.find( "Environment=MAGAOX_ROLE=ICC\n" ) != std::string::npos );
    REQUIRE( t.find( "Environment=PYTHONUNBUFFERED=1\n" ) != std::string::npos );

    appEntry                 server{ "isICC", "xindiserver", "", 1 };
    appEntry                 tunnel{ "ICC_RTC", "sshDigger", "", 2 };
    appEntry                 cam{ "camsci1", "picamCtrl", "", 3 };
    std::vector<std::string> tunnels{ "ICC_RTC" };

    std::string ds = dropIn( u, server, "/opt/MagAOX/bin", {}, "isICC", tunnels );
    REQUIRE( ds.find( "After=magaox-icc-app@ICC_RTC.service\n" ) != std::string::npos );
    REQUIRE( ds.find( "ExecStart=/opt/MagAOX/bin/xindiserver -n isICC\n" ) != std::string::npos );

    std::string dc = dropIn( u, cam, "/opt/MagAOX/bin", { { "WatchdogSec", "20" } }, "isICC", tunnels );
    REQUIRE( dc.find( "After=magaox-icc-app@isICC.service\n" ) != std::string::npos );
    REQUIRE( dc.find( "ExecStart=\nExecStart=/opt/MagAOX/bin/picamCtrl -n camsci1\n" ) != std::string::npos );
    REQUIRE( dc.find( "WatchdogSec=20\n" ) != std::string::npos );

    std::string dt = dropIn( u, tunnel, "/opt/MagAOX/bin", {}, "isICC", tunnels );
    REQUIRE( dt.find( "After=" ) == std::string::npos );
}

/// Service states are reported with ranks and colors, and apps run by hand stand out.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl classifies app states", "[xctrl]" )
{
    typedef std::map<std::string, std::string> props;
    props                                      running{ { "ActiveState", "active" }, { "SubState", "running" } };
    props stopped{ { "ActiveState", "inactive" }, { "SubState", "dead" }, { "Result", "success" } };

    appState autostarted = classify( running, true, true );
    REQUIRE( autostarted.rank == 0 );
    REQUIRE( autostarted.label == "running" );
    REQUIRE( std::string( autostarted.color ) == "\033[32m" ); // green

    appState manual = classify( running, true, false );
    REQUIRE( manual.rank == 1 );
    REQUIRE( manual.label == "manually started" );
    REQUIRE( std::string( manual.color ) == "\033[34m" ); // blue

    appState disabled = classify( stopped, true, false );
    REQUIRE( disabled.rank == 2 );
    REQUIRE( disabled.label == "disabled" );
    REQUIRE( std::string( disabled.color ) == "\033[33m" ); // yellow

    appState notStarted = classify( stopped, true, true );
    REQUIRE( notStarted.rank == 3 );
    REQUIRE( notStarted.label == "not started" );

    REQUIRE( classify( props{ { "ActiveState", "activating" } }, true, true ).label == "starting" );

    appState dead = classify( props{ { "ActiveState", "failed" }, { "Result", "watchdog" } }, true, false );
    REQUIRE( dead.rank == 5 );
    REQUIRE( dead.label == "dead (watchdog)" );
    REQUIRE( std::string( dead.color ) == "\033[31m" ); // red

    REQUIRE( classify( props{ { "ActiveState", "inactive" }, { "Result", "exit-code" } }, true, true ).rank == 5 );
    REQUIRE( classify( running, false, false ).label == "running, not registered" );
    REQUIRE( classify( props{}, true, true ).label == "unknown" );
}

/// Adding, enabling, disabling and deleting edit only the app's proclist lines.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl edits an app's proclist lines", "[xctrl]" )
{
    std::string text    = "# comment camsci1\n"
                          "isICC        xindiserver\n"
                          "camsci1      picamCtrl\n"
                          "#!camsci2    picamCtrl\n"
                          "#! -quietapp someExec\n"
                          "#camsci5     picamCtrl\n"
                          "camsci10     picamCtrl\n";
    int         changed = 0;

    SECTION( "disable marks the active line #!" )
    {
        std::string t = editProclist( text, "camsci1", proclistEdit::comment, "", changed );
        REQUIRE( changed == 1 );
        REQUIRE( t.find( "#!camsci1      picamCtrl\n" ) != std::string::npos );
        REQUIRE( t.find( "\ncamsci10     picamCtrl\n" ) != std::string::npos );
        REQUIRE( t.find( "# comment camsci1\n" ) == 0 );
    }

    SECTION( "enable removes #!, with or without a space after it, keeping the prefix" )
    {
        std::string t = editProclist( text, "camsci2", proclistEdit::uncomment, "camsci2 picamCtrl", changed );
        REQUIRE( changed == 1 );
        REQUIRE( t.find( "\ncamsci2    picamCtrl\n" ) != std::string::npos );

        t = editProclist( text, "quietapp", proclistEdit::uncomment, "-quietapp someExec", changed );
        REQUIRE( changed == 1 );
        REQUIRE( t.find( "\n-quietapp someExec\n" ) != std::string::npos );
    }

    SECTION( "enable of an active app changes nothing, enable of an unlisted app appends it" )
    {
        REQUIRE( editProclist( text, "camsci1", proclistEdit::uncomment, "camsci1 picamCtrl", changed ) == text );
        REQUIRE( changed == 0 );

        std::string t = editProclist( text, "newapp", proclistEdit::uncomment, "newapp someExec", changed );
        REQUIRE( changed == 1 );
        REQUIRE( t == text + "newapp someExec\n" );
    }

    SECTION( "# lines are only comments: never enabled, disabled or deleted" )
    {
        std::string withOld = text + "#camsci_old  camsci\n# camsci1  picamCtrl\n";

        REQUIRE( editProclist( withOld, "camsci5", proclistEdit::append, "#!camsci5 picamCtrl", changed ) ==
                 withOld + "#!camsci5 picamCtrl\n" );

        std::string t = editProclist( withOld, "camsci_old", proclistEdit::uncomment, "camsci_old camsci", changed );
        REQUIRE( changed == 1 ); // appended as a new line, the # comment stays
        REQUIRE( t.find( "#camsci_old  camsci\n" ) != std::string::npos );
        REQUIRE( t.find( "\ncamsci_old camsci\n" ) != std::string::npos );

        t = editProclist( withOld, "camsci1", proclistEdit::remove, "", changed );
        REQUIRE( changed == 1 ); // only the active line
        REQUIRE( t.find( "# camsci1  picamCtrl\n" ) != std::string::npos );

        std::istringstream in( withOld );
        proclist           pl = parseProclist( in );
        for( const auto &d : pl.disabled )
        {
            REQUIRE( d.name != "camsci_old" );
        }
    }

    SECTION( "delete removes active and disabled lines of that app only" )
    {
        std::string t = editProclist( text + "#!camsci1 picamCtrl\n", "camsci1", proclistEdit::remove, "", changed );
        REQUIRE( changed == 2 );
        REQUIRE( t.find( "camsci1 " ) == std::string::npos );
        REQUIRE( t.find( "camsci10" ) != std::string::npos );
        REQUIRE( t.find( "# comment camsci1" ) != std::string::npos );
    }

    SECTION( "add appends a disabled line only for an app with no line" )
    {
        std::string t = editProclist( text, "maths_CO2", proclistEdit::append, "#!maths_CO2 magAOXMaths", changed );
        REQUIRE( changed == 1 );
        REQUIRE( t == text + "#!maths_CO2 magAOXMaths\n" );

        REQUIRE( editProclist( text, "camsci2", proclistEdit::append, "#!camsci2 picamCtrl", changed ) == text );
        REQUIRE( changed == 0 );
        REQUIRE( editProclist( text, "camsci1", proclistEdit::append, "#!camsci1 picamCtrl", changed ) == text );
        REQUIRE( changed == 0 );
    }
}

/// A drop-in's directives are read back for comparing, repeated ones joined and resets left out.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl reads the directives of a drop-in", "[xctrl]" )
{
    directiveMap d = unitDirectives( "# Generated by xctrl sync\n[Unit]\nAfter=a.service\nAfter=b.service\n"
                                     "StartLimitBurst=10\n\n[Service]\nExecStart=\nExecStart=/opt/MagAOX/bin/x -n y\n"
                                     "MemoryMax=1G\n" );
    REQUIRE( d.size() == 4 );
    REQUIRE( d["After"] == "a.service, b.service" );
    REQUIRE( d["ExecStart"] == "/opt/MagAOX/bin/x -n y" );
    REQUIRE( d["StartLimitBurst"] == "10" );
    REQUIRE( d["MemoryMax"] == "1G" );
}

/// The cgroup, /proc and nvidia-smi formats status -vv reads, and why a service last stopped.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl reads process and cgroup statistics", "[xctrl]" )
{
    auto ev = parseKeyed( "low 0\nhigh 3\nmax 2\noom 1\noom_kill 1\noom_group_kill 0\n" );
    REQUIRE( ev["oom_kill"] == 1 );
    REQUIRE( ev["max"] == 2 );
    REQUIRE( ev["high"] == 3 );

    REQUIRE( psiSome10( "some avg10=1.25 avg60=0.50 avg300=0.10 total=12345\nfull avg10=0.75 avg60=0.00 "
                        "avg300=0.00 total=99\n" ) == Approx( 1.25 ) );
    REQUIRE( psiSome10( "" ) == -1 );

    std::string status = "Name:\tcamCtrl\nVmLck:\t  2048 kB\nThreads:\t7\nvoluntary_ctxt_switches:\t10\n"
                         "nonvoluntary_ctxt_switches:\t42\n";
    REQUIRE( procStatusField( status, "VmLck" ) == "2048 kB" );
    REQUIRE( procStatusField( status, "nonvoluntary_ctxt_switches" ) == "42" );
    REQUIRE( procStatusField( status, "voluntary_ctxt_switches" ) == "10" );
    REQUIRE( procStatusField( status, "VmSwap" ).empty() );

    // proc(5) fields: 12 majflt, 40 rt_priority, 41 policy (1, SCHED_FIFO); the name may hold spaces and parens
    std::string stat = "1234 (cam (x) 1) S 1 1234 1234 0 -1 4194560 100 0 7 0 5 6 0 0 -51 0 7 0 100 1000 200 "
                       "18446744073709551615 1 1 0 0 0 0 0 0 0 0 0 0 17 3 50 1 0 0 0\n";
    auto        f    = procStatFields( stat );
    REQUIRE( f[0] == "S" );   // field 3
    REQUIRE( f[9] == "7" );   // field 12
    REQUIRE( f[37] == "50" ); // field 40
    REQUIRE( f[38] == "1" );  // field 41

    auto use = parsePmon( "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa    command\n"
                          "# Idx           #    C/G      %      %      %      %      %      %    name\n"
                          "    0       4242     C     34      5      -      -      -      -    camCtrl\n"
                          "    1       4242     C      6      1      -      -      -      -    camCtrl\n"
                          "    0          -     -      -      -      -      -      -      -    -\n" );
    REQUIRE( use.size() == 1 );
    REQUIRE( use[4242].sm == 40 );
    REQUIRE( use[4242].mem == 6 );
    REQUIRE( use[4242].gpus == std::set<int>{ 0, 1 } );

    REQUIRE( lastStop( "watchdog", "3", "6" ) == "watchdog: dumped core (SIGABRT)" );
    REQUIRE( lastStop( "exit-code", "1", "1" ) == "exit-code: exited with status 1" );
    REQUIRE( lastStop( "signal", "2", "9" ) == "signal: killed by SIGKILL" );
    REQUIRE( lastStop( "success", "0", "0" ) == "success" );
    REQUIRE( lastStop( "", "0", "0" ) == "-" );
}

/// Files are only rewritten when their contents change.
/**
 * \ingroup xctrl_unit_test
 */
TEST_CASE( "xctrl writes files only when they change", "[xctrl]" )
{
    std::string dir  = std::filesystem::temp_directory_path() / ( "xctrl_test_" + std::to_string( getpid() ) );
    std::string path = dir + "/sub/file.conf";

    REQUIRE( writeIfChanged( path, "a\n", 0644 ) == 1 );
    REQUIRE( writeIfChanged( path, "a\n", 0644 ) == 0 );
    REQUIRE( writeIfChanged( path, "b\n", 0644 ) == 1 );

    std::filesystem::remove_all( dir );
}

} // namespace xctrlTest
} // namespace libXWCTest
