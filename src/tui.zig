//! The agent's screen on a terminal: the talk scrolls above a box pinned to the bottom, where the next message is
//! typed. The terminal does the scrolling: its scroll region ends above the box, so whatever is written to stdout
//! stays over it and leaves by the top into the terminal's own scrollback. Output goes on in the region's last row.
const std = @import("std");
const os = @import("os.zig");
const c = std.c;

/// Between `open` and `close`, where stdin and stdout are a terminal with room for the box.
pub var on = false;
var cooked: c.termios = undefined;
var rows: usize = 0;
var cols: usize = 0;
/// Lines of text the rows under the region have room for: the box's own, or more once it has shrunk.
var room: usize = 1;
/// Rows from the output's row down to the cursor, while it is in the box.
var below: usize = 0;
/// What the box's bottom border says, in parts with ` · ` between them.
var label: []const u8 = "";
var text: std.ArrayList(u8) = .empty;
var frame: std.ArrayList(u8) = .empty;
/// Bytes read from the keyboard and how many of them are taken.
var typed: [256]u8 = undefined;
var have: usize = 0;
var taken: usize = 0;
var resized: std.atomic.Value(bool) = .init(false);
const gpa = std.heap.c_allocator;

const dim = "\x1b[2m";
const plain = "\x1b[0m";

fn onResize(_: c.SIG) callconv(.c) void {
    resized.store(true, .monotonic);
}

/// Takes the terminal, if there is one: the box at the bottom, `what` in its border.
pub fn open(what: []const u8) void {
    if (c.isatty(0) == 0 or c.isatty(1) == 0 or c.tcgetattr(0, &cooked) != 0) return;
    size();
    if (rows < 8 or cols < 24) return;
    on = true;
    label = what;
    // No SA_RESTART: a resize wakes the read of a key.
    _ = c.sigaction(.WINCH, &.{ .handler = .{ .handler = onResize }, .mask = std.posix.sigemptyset(), .flags = 0 }, null);
    mode(true);
    os.writeAll(1, "\x1b[?2004h"); // pasted text comes marked
    settle();
    os.out("\x1b[{d};1H", .{rows - 3});
}

/// Gives the terminal back as it was, the box gone.
pub fn close() void {
    if (!on) return;
    on = false;
    os.out("\x1b[r\x1b[{d};1H\x1b[J\x1b[?2004l", .{rows - room - 1});
    _ = c.tcsetattr(0, .NOW, &cooked);
}

/// One frame of the mark that turns on the loading line. Each is one column.
const marks = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };

/// Shown while the model loads, which is silent for seconds. On the agent's screen it is a line of the talk,
/// just above the box, and the mark turns; on a plain terminal the same words are a line rewritten in place;
/// piped, one line.
pub const Loading = struct {
    what: []const u8 = "",
    note: [256]u8 = undefined,
    thread: ?std.Thread = null,
    stop_flag: std.atomic.Value(bool) = .init(false),
    /// A rewritten line, rather than the box.
    line: bool = false,
    shown: bool = false,

    pub fn start(self: *Loading, pack: []const u8) void {
        self.what = pack;
        if (!on and c.isatty(1) == 0) {
            os.out("loading {s}\n", .{pack});
            return;
        }
        self.line = !on;
        self.shown = true;
        self.stop_flag.store(false, .monotonic);
        self.show(marks[0]);
        self.thread = std.Thread.spawn(.{}, turn, .{self}) catch return;
    }

    /// The line goes away. Safe to call twice.
    pub fn stop(self: *Loading) void {
        if (self.thread) |thread| {
            self.stop_flag.store(true, .monotonic);
            thread.join();
            self.thread = null;
        }
        if (!self.shown) return;
        self.shown = false;
        os.out("\r\x1b[K", .{});
        if (on) draw("", null);
    }

    fn show(self: *Loading, mark: []const u8) void {
        const line = std.fmt.bufPrint(&self.note, "{s} loading {s}", .{ mark, self.what }) catch self.what;
        os.out("\r{s}\x1b[K", .{line});
        if (!self.line) draw("", null);
    }

    fn turn(self: *Loading) void {
        var at: usize = 1;
        while (!self.stop_flag.load(.monotonic)) {
            if (!self.line) fit();
            self.show(marks[at]);
            at = (at + 1) % marks.len;
            var req = c.timespec{ .sec = 0, .nsec = 80 * std.time.ns_per_ms };
            _ = c.nanosleep(&req, null);
        }
    }
};

/// `what` in the box's border from now on, drawn at once: while a reply comes, the border shows how it goes.
pub fn status(what: []const u8) void {
    label = what;
    if (on) draw("", null);
}

/// The box follows a window that changed, wherever the cursor is: asked while output flows and between keys.
pub fn fit() void {
    if (!on or !resized.swap(false, .monotonic)) return;
    if (below > 0) os.out("\x1b[{d}A\r", .{below});
    below = 0;
    settle();
}

/// Keys come as they are typed and are not shown. `signals`: Ctrl-C interrupts, as a reply under way needs;
/// without them it is a key like any other.
fn mode(signals: bool) void {
    var t = cooked;
    t.lflag.ICANON = false;
    t.lflag.ECHO = false;
    t.lflag.IEXTEN = false;
    t.lflag.ISIG = signals;
    t.iflag.ICRNL = false;
    t.iflag.IXON = false;
    t.cc[@intFromEnum(c.V.MIN)] = 1;
    t.cc[@intFromEnum(c.V.TIME)] = 0;
    _ = c.tcsetattr(0, .NOW, &t);
}

fn size() void {
    var ws: c.winsize = undefined;
    if (c.ioctl(1, c.T.IOCGWINSZ, &ws) != 0) return;
    rows = ws.row;
    cols = ws.col;
}

/// Lays the screen out for the window as it is now, the cursor where the output goes on: what is under it is
/// cleared, three rows are made there (the screen scrolls if it must), and the region ends above them. Setting
/// a region sends the cursor home: ESC 7 and ESC 8 keep it.
fn settle() void {
    size();
    room = 1;
    os.out("\x1b7\x1b[r\x1b8\x1b[J\x1bD\x1bD\x1bD\x1b[3A\x1b7\x1b[1;{d}r\x1b8", .{rows - 3});
    draw("", null);
}

/// Columns a character takes: none for one that joins the one before it, two for the wide ones of East Asia and
/// the emoji.
fn columns(cp: u21) usize {
    if ((cp >= 0x300 and cp < 0x370) or (cp >= 0x200b and cp <= 0x200f) or (cp >= 0xfe00 and cp <= 0xfe0f)) return 0;
    const wide = (cp >= 0x1100 and cp < 0x1160) or (cp >= 0x2e80 and cp < 0xa4d0) or (cp >= 0xac00 and cp < 0xd7a4) or (cp >= 0xf900 and cp < 0xfb00) or
        (cp >= 0xfe30 and cp < 0xfe50) or (cp >= 0xff00 and cp < 0xff61) or (cp >= 0xffe0 and cp < 0xffe7) or (cp >= 0x1f300 and cp < 0x1fb00) or (cp >= 0x20000 and cp < 0x40000);
    return if (wide) 2 else 1;
}

/// Bytes of the character at the head of `s`.
fn step(s: []const u8) usize {
    return @min(s.len, std.unicode.utf8ByteSequenceLength(s[0]) catch 1);
}

fn width(s: []const u8) usize {
    var w: usize = 0;
    var at: usize = 0;
    while (at < s.len) : (at += step(s[at..])) w += columns(std.unicode.utf8Decode(s[at..][0..step(s[at..])]) catch ' ');
    return w;
}

/// A text as the box shows it: broken at its line breaks and where a line is `wide` columns full.
const Lines = struct {
    text: []const u8,
    wide: usize,
    at: usize = 0,
    done: bool = false,

    fn next(l: *Lines) ?[]const u8 {
        if (l.done) return null;
        const start = l.at;
        var w: usize = 0;
        while (l.at < l.text.len) : (l.at += step(l.text[l.at..])) {
            const char = l.text[l.at..][0..step(l.text[l.at..])];
            if (char[0] == '\n') {
                l.at += 1;
                return l.text[start .. l.at - 1];
            }
            w += width(char);
            if (w > l.wide) return l.text[start..l.at];
        }
        l.done = true;
        return l.text[start..];
    }
};

fn add(comptime fmt: []const u8, args: anytype) void {
    frame.print(gpa, fmt, args) catch {};
}

/// Draws the box around `shown`, as many of its lines as half the screen has room for, the cursor at byte `cursor`
/// of it. Without one the box is only looked at, and the cursor stays where the output goes on.
fn draw(shown: []const u8, cursor: ?usize) void {
    frame.clearRetainingCapacity();
    var lines = Lines{ .text = shown, .wide = cols - 6 };
    var count: usize = 0;
    // The cursor's line and column: the first line it is in or at the end of.
    var at: ?[2]usize = null;
    while (lines.next()) |line| : (count += 1) {
        const start = line.ptr - shown.ptr;
        if (cursor) |byte| if (at == null and byte >= start and byte <= start + line.len) {
            at = .{ count, width(line[0 .. byte - start]) };
        };
    }
    const height = @min(count, (rows - 4) / 2);
    const first = if (at) |a| a[0] -| (height - 1) else 0;
    if (cursor == null) add("\x1b7", .{});
    if (height > room) {
        // The talk moves up to make the rows: line feeds in its last row.
        add("\x1b[{d};1H", .{rows - room - 2});
        for (room..height) |_| add("\n", .{});
        room = height;
        add("\x1b[1;{d}r", .{rows - room - 2});
    }
    const top = rows - height - 1;
    add("\x1b[{d};1H\x1b[J\x1b[{d};1H" ++ dim ++ "╭", .{ rows - room - 1, top });
    for (0..cols - 2) |_| add("─", .{});
    add("╮", .{});
    lines = .{ .text = shown, .wide = cols - 6 };
    for (0..first) |_| _ = lines.next();
    for (0..height) |i| {
        add("\x1b[{d};1H" ++ dim ++ "│" ++ plain ++ " {s} ", .{ top + 1 + i, if (first + i == 0) "❯" else " " });
        // A tab or another control character takes a column as a space does.
        for (lines.next().?) |byte| frame.append(gpa, if (byte < ' ' or byte == 0x7f) ' ' else byte) catch {};
        add("\x1b[{d};{d}H" ++ dim ++ "│", .{ top + 1 + i, cols });
    }
    // What the border has room for of the label: its parts from the first on go.
    var named = label;
    while (width(named) + 7 > cols) named = named[if (std.mem.indexOf(u8, named, " · ")) |part| part + 4 else named.len..];
    add("\x1b[{d};1H╰", .{rows});
    for (0..if (named.len > 0) cols - width(named) - 5 else cols - 2) |_| add("─", .{});
    if (named.len > 0) add(" {s} ─", .{named});
    add("╯" ++ plain, .{});
    if (at) |a| {
        below = top + 1 + a[0] - first - (rows - room - 2);
        add("\x1b[{d};{d}H", .{ rows - room - 2 + below, 5 + a[1] });
    } else add("\x1b8", .{});
    os.writeAll(1, frame.items);
}

/// The next byte typed. Null: none came within `ms` (as long as it takes if negative), a signal did, or stdin ended.
fn key(ms: c_int) ?u8 {
    if (taken == have) {
        var poll = [1]c.pollfd{.{ .fd = 0, .events = c.POLL.IN, .revents = 0 }};
        if (ms >= 0 and c.poll(&poll, 1, ms) <= 0) return null;
        const n = c.read(0, &typed, typed.len);
        if (n <= 0) return null;
        have = @intCast(n);
        taken = 0;
    }
    taken += 1;
    return typed[taken - 1];
}

/// The next message, typed in the box with `what` in its border: null when whoever types is done (Ctrl-D, or
/// Ctrl-C in an empty box). Enter sends it, and it joins the talk above; Ctrl-J or Alt-Enter breaks its line, as
/// the line breaks of pasted text do.
pub fn read(what: []const u8) ?[]const u8 {
    label = what;
    text.clearRetainingCapacity();
    var cursor: usize = 0;
    var pasting = false;
    mode(false);
    defer mode(true);
    while (true) {
        fit();
        // A burst of bytes (a paste, a character's several) is drawn once.
        if (taken == have) draw(text.items, cursor);
        const byte = key(-1) orelse if (resized.load(.monotonic)) continue else return null;
        const before = text.items[0..cursor];
        switch (byte) {
            '\r' => if (pasting) insert(&cursor, '\n') else if (std.mem.trim(u8, text.items, " \t\n").len > 0) break,
            '\n' => insert(&cursor, '\n'),
            0x03 => {
                if (text.items.len == 0) return null;
                cursor = text.items.len;
                cut(&cursor, 0);
            },
            0x04 => if (text.items.len == 0) return null,
            0x01 => cursor = 0,
            0x05 => cursor = text.items.len,
            0x15 => cut(&cursor, 0),
            // Ctrl-W: the word before the cursor, and the blanks after it.
            0x17 => cut(&cursor, if (std.mem.lastIndexOfAny(u8, std.mem.trimEnd(u8, before, " \n"), " \n")) |blank| blank + 1 else 0),
            0x7f, 0x08 => cut(&cursor, back(cursor)),
            0x1b => {
                // An arrow, Home or End, or a mark around pasted text. Esc alone is no key here.
                const next = key(20) orelse continue;
                if (next == '\r') insert(&cursor, '\n');
                if (next != '[' and next != 'O') continue;
                var seq: [8]u8 = undefined;
                var len: usize = 0;
                while (key(20)) |b| {
                    if (len < seq.len) seq[len] = b;
                    len += 1;
                    if (b >= 0x40 and b <= 0x7e) break;
                }
                const got = seq[0..@min(len, seq.len)];
                const eql = std.mem.eql;
                if (eql(u8, got, "D")) {
                    cursor = back(cursor);
                } else if (eql(u8, got, "C")) {
                    if (cursor < text.items.len) cursor += step(text.items[cursor..]);
                } else if (eql(u8, got, "H") or eql(u8, got, "1~")) {
                    cursor = 0;
                } else if (eql(u8, got, "F") or eql(u8, got, "4~")) {
                    cursor = text.items.len;
                } else if (eql(u8, got, "200~") or eql(u8, got, "201~")) {
                    pasting = got[2] == '0';
                }
            },
            else => if (byte >= ' ' or byte == '\t') insert(&cursor, byte),
        }
    }

    // The box is one line again, and what was typed goes where the output went on: after an empty row, and
    // before one.
    const output = rows - room - 2;
    room = 1;
    os.out("\x1b[1;{d}r\x1b[{d};1H\x1b[J\n\x1b[1m", .{ rows - 3, output });
    var lines = Lines{ .text = text.items, .wide = cols - 6 };
    var mark: []const u8 = "❯";
    while (lines.next()) |line| : (mark = " ") {
        os.out("{s} ", .{mark});
        os.writeAll(1, line);
        os.writeAll(1, "\n");
    }
    os.out(plain ++ "\n\x1b[{d};1H", .{rows - 3});
    below = 0;
    draw("", null);
    return text.items;
}

fn insert(cursor: *usize, byte: u8) void {
    text.insert(gpa, cursor.*, byte) catch return;
    cursor.* += 1;
}

/// Takes out the text from byte `from` to the cursor.
fn cut(cursor: *usize, from: usize) void {
    text.replaceRangeAssumeCapacity(from, cursor.* - from, &.{});
    cursor.* = from;
}

/// Where the character before byte `at` starts.
fn back(at: usize) usize {
    var i = at;
    while (i > 0) {
        i -= 1;
        if (text.items[i] & 0xc0 != 0x80) break;
    }
    return i;
}
