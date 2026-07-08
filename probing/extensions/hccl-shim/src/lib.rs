//! `libprofapi.so` shim — intercept MSProf, write `hccl.*` memtables, forward to CANN.

#![allow(clippy::missing_safety_doc)]
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

#[cfg(target_os = "linux")]
mod forward;
mod log;
mod msprof;
mod names;
pub mod tables;
pub use tables::register_docs;
mod writer;

#[cfg(not(target_os = "linux"))]
mod forward {
    use std::os::raw::{c_char, c_void};
    type ProfCommandHandle = Option<unsafe extern "C" fn(u32, *mut c_void, u32) -> i32>;
    pub fn forward_register(_: u32, _: ProfCommandHandle) -> i32 {
        0
    }
    pub fn forward_reg_type_info(_: u16, _: u32, _: *const c_char) -> i32 {
        0
    }
    pub fn forward_report_api(_: u32, _: *const c_void) -> i32 {
        0
    }
    pub fn forward_report_compact(_: u32, _: *const c_void, _: u32) -> i32 {
        0
    }
    pub fn forward_report_additional(_: u32, _: *const c_void, _: u32) -> i32 {
        0
    }
    pub fn forward_get_hash_id(_: *const c_char, _: u32) -> u64 {
        0
    }
    pub fn forward_sys_cycle_time() -> u64 {
        0
    }
}

pub use tables::{
    collectives_schema, context_ids_schema, host_ops_schema, mc2_streams_schema, tasks_schema,
    COLLECTIVES_FILE, CONTEXT_IDS_FILE, HOST_OPS_FILE, MC2_STREAMS_FILE, TASKS_FILE,
};

use std::os::raw::c_void;

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::msprof::{
    classify_additional, is_hccl_op_compact, read_additional_header, read_api, read_compact_header,
    read_context_id_info, read_hccl_info, read_hccl_op_info, read_mc2_comm_info, AdditionalKind,
    MSPROF_ADDITIONAL_HEADER, MSPROF_BLOB_HEADER,
};
use crate::names::{lookup_type_id, preseed_hashes};
use crate::writer::HcclWriter;

static WRITER: Lazy<Mutex<HcclWriter>> = Lazy::new(|| Mutex::new(HcclWriter::new()));
static LOG_API_CALLS: AtomicU32 = AtomicU32::new(0);
static LOG_COMPACT_CALLS: AtomicU32 = AtomicU32::new(0);
static LOG_ADDITIONAL_CALLS: AtomicU32 = AtomicU32::new(0);
static LOG_REPORT_DATA_CALLS: AtomicU32 = AtomicU32::new(0);

type ProfCommandHandle = Option<unsafe extern "C" fn(u32, *mut c_void, u32) -> i32>;

fn hash_fn(s: *const std::os::raw::c_char, l: u32) -> u64 {
    forward::forward_get_hash_id(s, l)
}

fn ensure_names() {
    preseed_hashes(hash_fn);
}

fn capture_api(aging: u32, ptr: *const c_void) {
    if ptr.is_null() {
        return;
    }
    log_report_once(&LOG_API_CALLS, format!("MsprofReportApi aging={aging}"));
    ensure_names();
    if let Some(api) = read_api(ptr as *const u8, crate::msprof::MSPROF_API_SIZE as u32) {
        WRITER.lock().record_api(aging, &api);
    }
}

fn capture_compact(_aging: u32, ptr: *const c_void, len: u32) {
    if ptr.is_null() {
        return;
    }
    log_report_once(
        &LOG_COMPACT_CALLS,
        format!("MsprofReportCompactInfo len={len}"),
    );
    ensure_names();
    let Some(header) = read_compact_header(ptr as *const u8, len) else {
        return;
    };
    let data_ptr = unsafe { (ptr as *const u8).add(MSPROF_BLOB_HEADER) };
    let type_name = lookup_type_id(header.type_id);
    if is_hccl_op_compact(&type_name, header.data_len) {
        if let Some(op) = read_hccl_op_info(data_ptr, header.data_len) {
            WRITER.lock().record_compact_hccl_op(&header, &op);
        }
    }
}

fn capture_additional(_aging: u32, ptr: *const c_void, len: u32) {
    if ptr.is_null() {
        return;
    }
    log_report_once(
        &LOG_ADDITIONAL_CALLS,
        format!("MsprofReportAdditionalInfo len={len}"),
    );
    ensure_names();
    let Some(header) = read_additional_header(ptr as *const u8, len) else {
        return;
    };
    let data_ptr = unsafe { (ptr as *const u8).add(MSPROF_ADDITIONAL_HEADER) };
    let type_name = lookup_type_id(header.type_id);
    match classify_additional(header.type_id, &type_name, header.data_len) {
        AdditionalKind::HcclTask => {
            if let Some(hccl) = read_hccl_info(data_ptr, header.data_len) {
                WRITER
                    .lock()
                    .record_task(&header, &hccl, header.data_len as i32);
            }
        }
        AdditionalKind::Mc2Comm => {
            if let Some(mc2) = read_mc2_comm_info(data_ptr, header.data_len) {
                WRITER.lock().record_mc2(&header, &mc2);
            }
        }
        AdditionalKind::ContextId => {
            if let Some(ctx) = read_context_id_info(data_ptr, header.data_len) {
                WRITER.lock().record_context(&header, &ctx);
            }
        }
        AdditionalKind::Unknown => {}
    }
}

fn log_report_once(counter: &AtomicU32, msg: String) {
    if std::env::var_os("PROBING_HCCL_SHIM_LOG").is_none() {
        return;
    }
    let n = counter.fetch_add(1, Ordering::Relaxed);
    if n < 8 {
        crate::log::info(msg);
    }
}

#[cfg(target_os = "linux")]
mod export {
    use std::os::raw::{c_char, c_void};

    use super::*;

    type HcclComm = *mut c_void;
    type HcclStream = *mut c_void;
    type HcclResult = i32;
    type HcclReduceLike = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        u64,
        i32,
        i32,
        HcclComm,
        HcclStream,
    ) -> HcclResult;
    type HcclRootLike =
        unsafe extern "C" fn(*mut c_void, u64, i32, u32, HcclComm, HcclStream) -> HcclResult;
    type HcclAllGatherLike =
        unsafe extern "C" fn(*mut c_void, *mut c_void, u64, i32, HcclComm, HcclStream) -> HcclResult;

    unsafe fn next_sym<T>(name: &std::ffi::CStr) -> Option<T> {
        let sym = libc::dlsym(libc::RTLD_NEXT, name.as_ptr());
        if !sym.is_null() {
            Some(std::mem::transmute_copy(&sym))
        } else {
            let handle = libc::dlopen(c"libhccl.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
            if handle.is_null() {
                return None;
            }
            let sym = libc::dlsym(handle, name.as_ptr());
            if sym.is_null() {
                None
            } else {
                Some(std::mem::transmute_copy(&sym))
            }
        }
    }

    fn record_direct(op_name: &str, begin_ns: i64, end_ns: i64, count: u64, data_type: i32) {
        WRITER
            .lock()
            .record_direct_collective(op_name, begin_ns, end_ns, count, data_type);
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofRegisterCallback(
        module_id: u32,
        handle: ProfCommandHandle,
    ) -> i32 {
        forward::forward_register(module_id, handle)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofRegTypeInfo(
        level: u16,
        type_id: u32,
        type_name: *const c_char,
    ) -> i32 {
        ensure_names();
        crate::names::register_type_info(type_id, type_name, hash_fn);
        forward::forward_reg_type_info(level, type_id, type_name)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofInit(data_type: u32, data: *mut c_void, len: u32) -> i32 {
        forward::forward_init(data_type, data, len)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofFinalize() -> i32 {
        forward::forward_finalize()
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofReportApi(aging_flag: u32, api: *const c_void) -> i32 {
        capture_api(aging_flag, api);
        forward::forward_report_api(aging_flag, api)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofReportEvent(aging_flag: u32, event: *const c_void) -> i32 {
        forward::forward_report_event(aging_flag, event)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofReportCompactInfo(
        aging_flag: u32,
        data: *const c_void,
        length: u32,
    ) -> i32 {
        capture_compact(aging_flag, data, length);
        forward::forward_report_compact(aging_flag, data, length)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofReportAdditionalInfo(
        aging_flag: u32,
        data: *const c_void,
        length: u32,
    ) -> i32 {
        capture_additional(aging_flag, data, length);
        forward::forward_report_additional(aging_flag, data, length)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofReportData(
        module_id: u32,
        type_id: u32,
        data: *mut c_void,
        len: u32,
    ) -> i32 {
        log_report_once(
            &LOG_REPORT_DATA_CALLS,
            format!("MsprofReportData module={module_id} type={type_id} len={len}"),
        );
        forward::forward_report_data(module_id, type_id, data, len)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofSetConfig(
        config_type: u32,
        config: *const c_char,
        len: usize,
    ) -> i32 {
        forward::forward_set_config(config_type, config, len)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofNotifySetDevice(
        chip_id: u32,
        device_id: u32,
        is_open: bool,
    ) -> i32 {
        forward::forward_notify_set_device(chip_id, device_id, is_open)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofStart(data_type: u32, data: *const c_void, len: u32) -> i32 {
        forward::forward_start(data_type, data, len)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofStop(data_type: u32, data: *const c_void, len: u32) -> i32 {
        forward::forward_stop(data_type, data, len)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofGetHashId(hash_info: *const c_char, length: u32) -> u64 {
        ensure_names();
        let hash = forward::forward_get_hash_id(hash_info, length);
        crate::names::register_hash_string(hash_info, length, hash);
        hash
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofStr2Id(hash_info: *const c_char, length: usize) -> u64 {
        ensure_names();
        let hash = forward::forward_str2id(hash_info, length);
        crate::names::register_hash_string(hash_info, length as u32, hash);
        hash
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofSetDeviceIdByGeModelIdx(
        ge_model_idx: u32,
        device_id: u32,
    ) -> i32 {
        forward::forward_set_device_by_model(ge_model_idx, device_id)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofUnsetDeviceIdByGeModelIdx(
        ge_model_idx: u32,
        device_id: u32,
    ) -> i32 {
        forward::forward_unset_device_by_model(ge_model_idx, device_id)
    }

    #[no_mangle]
    pub unsafe extern "C" fn MsprofSysCycleTime() -> u64 {
        forward::forward_sys_cycle_time()
    }

    #[no_mangle]
    pub unsafe extern "C" fn HcclAllReduce(
        send_buf: *mut c_void,
        recv_buf: *mut c_void,
        count: u64,
        data_type: i32,
        op: i32,
        comm: HcclComm,
        stream: HcclStream,
    ) -> HcclResult {
        let begin = crate::writer::now_ns();
        let result = if let Some(real) = next_sym::<HcclReduceLike>(c"HcclAllReduce") {
            real(send_buf, recv_buf, count, data_type, op, comm, stream)
        } else {
            -1
        };
        record_direct("HcclAllReduce", begin, crate::writer::now_ns(), count, data_type);
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn HcclReduceScatter(
        send_buf: *mut c_void,
        recv_buf: *mut c_void,
        recv_count: u64,
        data_type: i32,
        op: i32,
        comm: HcclComm,
        stream: HcclStream,
    ) -> HcclResult {
        let begin = crate::writer::now_ns();
        let result = if let Some(real) = next_sym::<HcclReduceLike>(c"HcclReduceScatter") {
            real(send_buf, recv_buf, recv_count, data_type, op, comm, stream)
        } else {
            -1
        };
        record_direct(
            "HcclReduceScatter",
            begin,
            crate::writer::now_ns(),
            recv_count,
            data_type,
        );
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn HcclAllGather(
        send_buf: *mut c_void,
        recv_buf: *mut c_void,
        send_count: u64,
        data_type: i32,
        comm: HcclComm,
        stream: HcclStream,
    ) -> HcclResult {
        let begin = crate::writer::now_ns();
        let result = if let Some(real) = next_sym::<HcclAllGatherLike>(c"HcclAllGather") {
            real(send_buf, recv_buf, send_count, data_type, comm, stream)
        } else {
            -1
        };
        record_direct(
            "HcclAllGather",
            begin,
            crate::writer::now_ns(),
            send_count,
            data_type,
        );
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn HcclBroadcast(
        buf: *mut c_void,
        count: u64,
        data_type: i32,
        root: u32,
        comm: HcclComm,
        stream: HcclStream,
    ) -> HcclResult {
        let begin = crate::writer::now_ns();
        let result = if let Some(real) = next_sym::<HcclRootLike>(c"HcclBroadcast") {
            real(buf, count, data_type, root, comm, stream)
        } else {
            -1
        };
        record_direct("HcclBroadcast", begin, crate::writer::now_ns(), count, data_type);
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn HcclReduce(
        send_buf: *mut c_void,
        recv_buf: *mut c_void,
        count: u64,
        data_type: i32,
        op: i32,
        root: u32,
        comm: HcclComm,
        stream: HcclStream,
    ) -> HcclResult {
        type HcclReduceFn = unsafe extern "C" fn(
            *mut c_void,
            *mut c_void,
            u64,
            i32,
            i32,
            u32,
            HcclComm,
            HcclStream,
        ) -> HcclResult;
        let begin = crate::writer::now_ns();
        let result = if let Some(real) = next_sym::<HcclReduceFn>(c"HcclReduce") {
            real(send_buf, recv_buf, count, data_type, op, root, comm, stream)
        } else {
            -1
        };
        record_direct("HcclReduce", begin, crate::writer::now_ns(), count, data_type);
        result
    }
}

#[cfg(not(target_os = "linux"))]
mod stub {
    pub const BUILD_NOTE: &str = "probing-hccl-shim: libprofapi.so built on Linux only";
}
