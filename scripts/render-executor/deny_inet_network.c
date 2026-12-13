#define _GNU_SOURCE

#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

/*
 * Renderer-only LD_PRELOAD guard.  AF_INET/AF_INET6 creation and connection
 * are denied before libc can perform them.  The append-only text log is
 * deliberately metadata-only: it never reads renderer inputs or outputs.
 */

static void audit_line(const char *event, int family) {
    const char *path = getenv("SAVAGE_NET_GUARD_LOG");
    if (path == NULL || path[0] == '\0') {
        return;
    }
    char line[192];
    long pid = syscall(SYS_getpid);
    int n = snprintf(line, sizeof(line), "%s pid=%ld family=%d\n", event, pid, family);
    if (n <= 0) {
        return;
    }
    int fd = (int)syscall(SYS_openat, AT_FDCWD, path,
                          O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd >= 0) {
        (void)syscall(SYS_write, fd, line, (size_t)n);
        (void)syscall(SYS_close, fd);
    }
}

__attribute__((constructor)) static void savage_net_guard_loaded(void) {
    audit_line("NET_GUARD_LOADED", AF_UNSPEC);
}

static int is_inet_family(int family) {
    return family == AF_INET || family == AF_INET6;
}

int socket(int domain, int type, int protocol) {
    if (is_inet_family(domain)) {
        audit_line("DENY_SOCKET", domain);
        errno = EPERM;
        return -1;
    }
    static int (*real_socket)(int, int, int) = NULL;
    if (real_socket == NULL) {
        real_socket = dlsym(RTLD_NEXT, "socket");
    }
    return real_socket(domain, type, protocol);
}

int connect(int fd, const struct sockaddr *addr, socklen_t len) {
    int family = addr == NULL ? AF_UNSPEC : addr->sa_family;
    if (is_inet_family(family)) {
        audit_line("DENY_CONNECT", family);
        errno = EPERM;
        return -1;
    }
    static int (*real_connect)(int, const struct sockaddr *, socklen_t) = NULL;
    if (real_connect == NULL) {
        real_connect = dlsym(RTLD_NEXT, "connect");
    }
    return real_connect(fd, addr, len);
}

ssize_t sendto(int fd, const void *buf, size_t len, int flags,
               const struct sockaddr *dest, socklen_t addrlen) {
    int family = dest == NULL ? AF_UNSPEC : dest->sa_family;
    if (is_inet_family(family)) {
        audit_line("DENY_SENDTO", family);
        errno = EPERM;
        return -1;
    }
    static ssize_t (*real_sendto)(int, const void *, size_t, int,
                                  const struct sockaddr *, socklen_t) = NULL;
    if (real_sendto == NULL) {
        real_sendto = dlsym(RTLD_NEXT, "sendto");
    }
    return real_sendto(fd, buf, len, flags, dest, addrlen);
}

ssize_t sendmsg(int fd, const struct msghdr *msg, int flags) {
    int family = AF_UNSPEC;
    if (msg != NULL && msg->msg_name != NULL &&
        msg->msg_namelen >= sizeof(sa_family_t)) {
        family = ((const struct sockaddr *)msg->msg_name)->sa_family;
    }
    if (is_inet_family(family)) {
        audit_line("DENY_SENDMSG", family);
        errno = EPERM;
        return -1;
    }
    static ssize_t (*real_sendmsg)(int, const struct msghdr *, int) = NULL;
    if (real_sendmsg == NULL) {
        real_sendmsg = dlsym(RTLD_NEXT, "sendmsg");
    }
    return real_sendmsg(fd, msg, flags);
}

int getaddrinfo(const char *node, const char *service,
                const struct addrinfo *hints, struct addrinfo **res) {
    (void)node;
    (void)service;
    (void)hints;
    if (res != NULL) {
        *res = NULL;
    }
    audit_line("DENY_GETADDRINFO", AF_UNSPEC);
    return EAI_FAIL;
}

struct hostent *gethostbyname(const char *name) {
    (void)name;
    audit_line("DENY_GETHOSTBYNAME", AF_INET);
    h_errno = HOST_NOT_FOUND;
    return NULL;
}

struct hostent *gethostbyname2(const char *name, int af) {
    (void)name;
    audit_line("DENY_GETHOSTBYNAME2", af);
    h_errno = HOST_NOT_FOUND;
    return NULL;
}
