#include "ServiceEndpoint.hpp"
#include <QtTest/QtTest>

class ServiceEndpointTest : public QObject
{
    Q_OBJECT
private slots:
    void defaultsAndTunnels()
    {
        QCOMPARE(vc3d::serviceEndpoint("gpu-host", 9999), QUrl("https://gpu-host:9999"));
        QCOMPARE(vc3d::serviceEndpoint("127.0.0.1", 19999), QUrl("http://127.0.0.1:19999"));
        QCOMPARE(vc3d::serviceEndpoint("localhost", 9999), QUrl("http://localhost:9999"));
        QCOMPARE(vc3d::serviceEndpoint("::1", 9999), QUrl("http://[::1]:9999"));
        QCOMPARE(vc3d::serviceEndpoint("https://gpu-host", 8443), QUrl("https://gpu-host:8443"));
        QCOMPARE(vc3d::serviceEndpoint("https://gpu-host/", 8443), QUrl("https://gpu-host:8443"));
        QCOMPARE(vc3d::serviceEndpoint("https://gpu-host/fit/", 8443), QUrl("https://gpu-host:8443/fit"));
    }
    void rejectInsecureRemote()
    {
        for (const auto& endpoint : {"http://gpu-host:9999", "http://192.168.1.2:9999",
                                    "http://localhost.evil:9999", "http://0.0.0.0:9999",
                                    "https://user:secret@gpu-host", "https://gpu-host?query=1",
                                    "https://gpu-host#fragment", "ftp://gpu-host", "https://"}) {
            QVERIFY2(!vc3d::isSecureServiceEndpoint(QUrl(endpoint)), endpoint);
            QVERIFY2(vc3d::serviceEndpoint(endpoint, 9999).isEmpty(), endpoint);
        }
        QVERIFY(vc3d::serviceEndpoint("gpu-host", 0).isEmpty());
        QVERIFY(vc3d::serviceEndpoint("gpu-host", 65536).isEmpty());
    }
};
QTEST_GUILESS_MAIN(ServiceEndpointTest)
#include "test_service_endpoint.moc"
