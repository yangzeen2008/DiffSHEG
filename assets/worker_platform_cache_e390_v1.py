"""Transfer actual same-host stdlib uname metadata, without replacing any function."""
import os,platform,socket,sys


def collect():
    value=platform.uname()  # Real standard-library Windows version query.
    return dict(fields=list(value._fields),values=[getattr(value,k) for k in value._fields],
        sys_platform=sys.platform,os_name=os.name,hostname=socket.gethostname(),
        native_windows_version=list(sys.getwindowsversion()),
        native_platform_version=list(sys.getwindowsversion().platform_version))


def install(record,require):
    require(sys.platform==record['sys_platform']=='win32' and os.name==record['os_name']=='nt'
        and socket.gethostname()==record['hostname'] and list(sys.getwindowsversion())==record['native_windows_version']
        and list(sys.getwindowsversion().platform_version)==record['native_platform_version'],
        'Actual same-host Windows metadata; never a guessed or mocked platform')
    require(record['fields']==list(platform.uname_result._fields)==['system','node','release','version','machine']
        and record['values'][0]=='Windows' and record['values'][1]==record['hostname'], 'Exact real stdlib uname schema')
    functions=(platform.system,platform.uname,platform.win32_ver,platform._syscmd_ver)
    value=platform.uname_result(*record['values'])
    if platform._uname_cache is not None:
        require([getattr(platform._uname_cache,k) for k in record['fields']]==record['values'],'Existing actual cache agrees')
    else:platform._uname_cache=value
    require([getattr(platform.uname(),k) for k in record['fields']]==record['values']
        and platform.system()=='Windows' and functions==(platform.system,platform.uname,platform.win32_ver,platform._syscmd_ver),
        'Normal actual uname cache and original standard-library functions preserved')
    return dict(status='ACTUAL_SAME_HOST_UNAME_CACHE_INSTALLED_ORIGINAL_FUNCTIONS_PRESERVED',
        values=record['values'],sys_platform=sys.platform,original_platform_functions_preserved=True)
