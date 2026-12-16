/* 只加载在这次离线回放测试进程树中，允许本机通信，记录并拒绝外部地址。 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <unistd.h>

int ai_eyes_offline_check(void){return 1;}
static void note(char event){
    const char *path=getenv("AI_EYES_OFFLINE_CHECK_LOG");if(!path)return;
    int f=open(path,O_APPEND|O_WRONLY|O_CREAT,0600);
    if(f>=0){char buf[48];int n=snprintf(buf,sizeof(buf),"%c %ld\n",event,(long)getpid());if(n>0)(void)write(f,buf,n);close(f);}
}
__attribute__((constructor)) static void started(void){note('S');}
static int prohibited(const struct sockaddr *addr){
    if(!addr)return 0;
    if(addr->sa_family==AF_INET)return (ntohl(((const struct sockaddr_in *)addr)->sin_addr.s_addr)>>24)!=127;
    if(addr->sa_family==AF_INET6)return !IN6_IS_ADDR_LOOPBACK(&((const struct sockaddr_in6 *)addr)->sin6_addr);
    return 0;
}
int connect(int fd,const struct sockaddr *addr,socklen_t n){
    if(prohibited(addr)){note('B');errno=ENETUNREACH;return -1;}
    int (*real)(int,const struct sockaddr *,socklen_t)=dlsym(RTLD_NEXT,"connect");return real(fd,addr,n);
}
ssize_t sendto(int fd,const void *buf,size_t size,int flags,const struct sockaddr *addr,socklen_t n){
    if(prohibited(addr)){note('B');errno=ENETUNREACH;return -1;}
    ssize_t (*real)(int,const void *,size_t,int,const struct sockaddr *,socklen_t)=dlsym(RTLD_NEXT,"sendto");
    return real(fd,buf,size,flags,addr,n);
}
ssize_t sendmsg(int fd,const struct msghdr *msg,int flags){
    if(msg && prohibited(msg->msg_name)){note('B');errno=ENETUNREACH;return -1;}
    ssize_t (*real)(int,const struct msghdr *,int)=dlsym(RTLD_NEXT,"sendmsg");return real(fd,msg,flags);
}
