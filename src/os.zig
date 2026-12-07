//! The few OS services Mote needs, straight from libc: stdout, a monotonic clock, whole-file reads, directories.
const std = @import("std");

/// Formatted write to stdout.
pub fn out(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    writeAll(1, s);
}

pub fn writeAll(fd: c_int, bytes: []const u8) void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = std.c.write(fd, bytes.ptr + done, bytes.len - done);
        if (n <= 0) return;
        done += @intCast(n);
    }
}

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Seconds since the Unix epoch.
pub fn unixTime() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.REALTIME, &ts);
    return ts.sec;
}

pub fn msSince(t0: u64) f64 {
    return @as(f64, @floatFromInt(nowNs() - t0)) / std.time.ns_per_ms;
}

/// Bytes of the file at `path`, 0 if there is none.
pub fn fileSize(path: []const u8) usize {
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const z = std.fmt.bufPrintSentinel(&pbuf, "{s}", .{path}, 0) catch return 0;
    var st: std.c.Stat = undefined;
    return if (std.c.stat(z, &st) == 0) @intCast(st.size) else 0;
}

/// The whole file at `path`, caller frees.
pub fn readFile(gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const z = try std.fmt.bufPrintSentinel(&pbuf, "{s}", .{path}, 0);
    const fd = std.c.open(z, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    const size = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (size < 0) return error.StatFailed;
    const buf = try gpa.alloc(u8, @intCast(size));
    errdefer gpa.free(buf);
    var done: usize = 0;
    while (done < buf.len) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(done));
        if (n <= 0) return error.ReadFailed;
        done += @intCast(n);
    }
    return buf;
}

/// Makes the directories above the file at `path`.
pub fn makeDirs(path: [:0]u8) void {
    var at: usize = 1;
    while (std.mem.indexOfScalarPos(u8, path, at, '/')) |slash| : (at = slash + 1) {
        path[slash] = 0;
        _ = std.c.mkdir(path, 0o755);
        path[slash] = '/';
    }
}

/// The directory holding the running executable (no trailing slash), symlinks resolved: a package manager
/// puts `bin/mote` beside `libexec/mote`, and `kernels/` is beside the binary, not the link.
pub fn exeDir(buf: *[std.fs.max_path_bytes]u8) ![]const u8 {
    var n: u32 = buf.len;
    if (_NSGetExecutablePath(buf, &n) != 0) return error.NameTooLong;
    return dirname(try resolve(buf));
}

/// The executable path as `_NSGetExecutablePath` gave it, followed through symlinks when it is one. A path
/// realpath cannot follow is used as it is.
fn resolve(buf: *[std.fs.max_path_bytes]u8) ![]const u8 {
    var zbuf: [std.fs.max_path_bytes]u8 = undefined;
    const z = try std.fmt.bufPrintSentinel(&zbuf, "{s}", .{std.mem.sliceTo(buf, 0)}, 0);
    if (std.c.realpath(z, buf)) |resolved| return std.mem.sliceTo(resolved, 0);
    return std.mem.sliceTo(buf, 0);
}

fn dirname(path: []const u8) ![]const u8 {
    return path[0 .. std.mem.lastIndexOfScalar(u8, path, '/') orelse return error.BadPath];
}

extern "c" fn _NSGetExecutablePath(buf: [*]u8, size: *u32) c_int;

pub const Mutex = struct {
    m: std.c.pthread_mutex_t = .{},

    pub fn lock(self: *Mutex) void {
        _ = std.c.pthread_mutex_lock(&self.m);
    }

    pub fn unlock(self: *Mutex) void {
        _ = std.c.pthread_mutex_unlock(&self.m);
    }
};
