// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "doc/proxywarning.h"

using namespace Qt::StringLiterals;

TEST_CASE("A proxy warning only grants permissions that were explicitly confirmed", "[project][proxywarning]")
{
    const QMap<QString, QString> original{{u"proxyparams"_s, u"-testProxyOption=1 -testProxyOption 2"_s},
                                         {u"proxyextension"_s, u"mp4"_s},
                                         {u"proxyresize"_s, u"640"_s}};
    auto properties = original;
    ProxyWarning warning(u"Coast.wmproj"_s, u"ffmpeg"_s, properties);
    REQUIRE(warning.required());
    REQUIRE_FALSE(warning.blocked());
    CHECK(warning.commandHtml().count(u"<span "_s) == 2);

    SECTION("Closing the window aborts loading")
    {
        CHECK_FALSE(warning.apply(properties));
        CHECK(properties == original);
        CHECK(warning.parametersToRemember().isEmpty());
    }
    SECTION("An inactive always flag cannot grant a permanent exception")
    {
        warning.accept(false, true);
        REQUIRE(warning.apply(properties));
        CHECK_FALSE(properties.contains(u"proxyparams"_s));
        CHECK_FALSE(properties.contains(u"proxyextension"_s));
        CHECK(properties.value(u"proxyresize"_s) == u"640"_s);
        CHECK(warning.parametersToRemember().isEmpty());
    }
    SECTION("Project-only permission does not change the list of trusted options")
    {
        warning.accept(true, false);
        REQUIRE(warning.apply(properties));
        CHECK(properties == original);
        CHECK(warning.parametersToRemember().isEmpty());
    }
    SECTION("Explicit permanent permission records each option name once")
    {
        warning.accept(true, true);
        REQUIRE(warning.apply(properties));
        CHECK(properties == original);
        CHECK(warning.parametersToRemember() == QStringList{u"testProxyOption"_s});
    }
}

TEST_CASE("Forbidden proxy settings can only be discarded or aborted", "[project][proxywarning]")
{
    QMap<QString, QString> properties{{u"proxyparams"_s, u"-testProxyOption 1"_s}, {u"proxyextension"_s, u"mp4"_s}};
    SECTION("Forbidden option")
    {
        properties[u"proxyparams"_s] = u"-metadata title=Coast"_s;
    }
    SECTION("Forbidden option with backslashes")
    {
        properties[u"proxyparams"_s] = u"-meta\\data title=Coast"_s;
    }
    SECTION("Oversized extension")
    {
        properties[u"proxyextension"_s] = u"123456789"_s;
    }
    ProxyWarning warning(u"Coast.wmproj"_s, u"ffmpeg"_s, properties);
    REQUIRE(warning.blocked());
    CHECK_FALSE(warning.apply(properties));
    warning.accept(true, true);
    CHECK(warning.apply(properties));
    CHECK(properties.isEmpty());
    CHECK(warning.parametersToRemember().isEmpty());
}

TEST_CASE("Proxy commands are displayed literally", "[project][proxywarning]")
{
    QMap<QString, QString> properties;
    ProxyWarning empty({}, {}, properties);
    CHECK_FALSE(empty.required());
    CHECK(empty.apply(properties));
    properties.insert(u"proxyparams"_s, u"-testProxyOption <img> & value"_s);
    properties.insert(u"proxyextension"_s, u"12345678"_s);
    ProxyWarning warning({}, u"<tool>"_s, properties);
    CHECK_FALSE(warning.blocked());
    const auto html = warning.commandHtml();
    CHECK(html.contains(u"&lt;tool&gt;"_s));
    CHECK(html.contains(u"&lt;img&gt; &amp; value"_s));
    CHECK_FALSE(html.contains(u"<img>"_s));
}
