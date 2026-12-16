"""为独立对齐进程选择Windows性能类CPU；子进程会继承，因此只在无训练子进程的入口使用。"""
import ctypes,os,struct


def _prefer_performance_cores():
    if os.name!='nt':return dict(applied=False,reason='not_windows')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=ctypes.c_void_p
    current=kernel.GetCurrentProcess()
    for name,handle in (('GetProcessDefaultCpuSets',current),('GetThreadSelectedCpuSets',None)):
        if handle is None:
            kernel.GetCurrentThread.restype=ctypes.c_void_p;handle=kernel.GetCurrentThread()
        function=getattr(kernel,name)
        function.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong),ctypes.c_ulong,ctypes.POINTER(ctypes.c_ulong)]
        indexes=(ctypes.c_ulong*64)();count=ctypes.c_ulong()
        if not function(handle,indexes,64,ctypes.byref(count)):raise ctypes.WinError(ctypes.get_last_error())
        if count.value:return dict(applied=False,reason='existing_cpu_set_constraint')
    kernel.GetSystemCpuSetInformation.argtypes=[ctypes.c_void_p,ctypes.c_ulong,ctypes.POINTER(ctypes.c_ulong),ctypes.c_void_p,ctypes.c_ulong]
    needed=ctypes.c_ulong()
    initial=kernel.GetSystemCpuSetInformation(None,0,ctypes.byref(needed),current,0)
    if not needed.value or needed.value>1048576 or (not initial and ctypes.get_last_error()!=122):raise ValueError('CPU Set查询失败')
    for attempt in range(2):
        buffer=ctypes.create_string_buffer(needed.value)
        if kernel.GetSystemCpuSetInformation(buffer,len(buffer),ctypes.byref(needed),current,0):break
        if ctypes.get_last_error()!=122 or attempt==1 or needed.value>1048576:raise ctypes.WinError(ctypes.get_last_error())
    rows=[];offset=0
    while offset<needed.value:
        if needed.value-offset<8:raise ValueError('CPU Set头部截断')
        size,kind=struct.unpack_from('<II',buffer.raw,offset)
        if size<8 or offset+size>needed.value or (kind==0 and size<20):raise ValueError('CPU Set格式无效')
        if kind==0:
            _,group,logical,core,llc,node,efficiency,flags=struct.unpack_from('<IHBBBBBB',buffer.raw,offset+8)
            rows.append(dict(group=group,logical=logical,efficiency=efficiency,flags=flags))
        offset+=size
    if not rows or any(row['group']!=0 for row in rows):return dict(applied=False,reason='unsupported_processor_groups')
    levels={r['efficiency'] for r in rows}
    if len(levels)<2:return dict(applied=False,reason='uniform_cores')
    process_mask=ctypes.c_size_t();system_mask=ctypes.c_size_t()
    kernel.GetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
    if not kernel.GetProcessAffinityMask(current,ctypes.byref(process_mask),ctypes.byref(system_mask)):raise ctypes.WinError(ctypes.get_last_error())
    selected=sorted({r['logical'] for r in rows if r['efficiency']==max(levels) and process_mask.value&(1<<r['logical']) and not (r['flags']&2 and not r['flags']&4)})
    mask=0
    for index in selected:mask|=1<<index
    if not mask:return dict(applied=False,reason='no_allowed_performance_core')
    if mask&(process_mask.value&system_mask.value)!=mask:return dict(applied=False,reason='affinity_subset_invalid')
    kernel.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    if not kernel.SetProcessAffinityMask(current,mask):raise ctypes.WinError(ctypes.get_last_error())
    return dict(applied=True,logical_processors=selected,old_mask=process_mask.value,new_mask=mask,
        selected_parked_at_query=sum(bool(r['flags']&1) for r in rows if r['logical'] in selected))


def prefer_performance_cores():
    try:return _prefer_performance_cores()
    except (OSError,AttributeError,ValueError,TypeError,struct.error) as error:
        return dict(applied=False,reason='default_scheduling_fallback',error=str(error))
