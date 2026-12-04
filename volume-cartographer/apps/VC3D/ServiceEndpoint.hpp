#pragma once

#include <QHostAddress>
#include <QUrl>

namespace vc3d {
// Loopback HTTP covers local services and the local end of an SSH forward.
// Never resolve arbitrary hostnames to decide whether plaintext is permitted.
inline bool isLoopbackHost(const QString& host)
{
    return host.compare(QStringLiteral("localhost"), Qt::CaseInsensitive) == 0
        || QHostAddress(host).isLoopback();
}

inline bool isSecureServiceEndpoint(const QUrl& url)
{
    return url.isValid() && !url.host().isEmpty() && url.userInfo().isEmpty()
        && !url.hasQuery() && !url.hasFragment()
        && (url.scheme() == QStringLiteral("https")
            || (url.scheme() == QStringLiteral("http") && isLoopbackHost(url.host())));
}

inline QUrl serviceEndpoint(const QString& host, int port)
{
    QUrl url;
    if (host.contains(QStringLiteral("://"))) {
        url = QUrl(host);
    } else {
        url.setHost(host);
        url.setScheme(isLoopbackHost(url.host()) ? QStringLiteral("http") : QStringLiteral("https"));
    }
    url.setPort(port);
    if (port < 1 || port > 65535 || !isSecureServiceEndpoint(url)) return {};
    // Callers append /health, /jobs, etc. Accept a pasted base URL ending in /.
    while (url.path().endsWith('/')) url.setPath(url.path().chopped(1));
    return url;
}
} // namespace vc3d
