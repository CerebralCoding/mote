//! A bare coding agent in this terminal, on the engine in this process. Its tools are pi's four (read, bash, edit,
//! write: their descriptions, parameters and replies) and its system prompt is pi's, less what is pi's own. The
//! conversation is a JSON array of OpenAI messages, rendered whole for every reply: the prefix cache makes that the
//! new tokens' work. On a terminal the messages are typed in a box at its bottom (tui.zig); elsewhere a line of
//! stdin is one.
const std = @import("std");
const api = @import("api.zig");
const chat = @import("chat.zig");
const http = @import("http.zig");
const os = @import("os.zig");
const tui = @import("tui.zig");
const c = std.c;
const Value = std.json.Value;
const field = api.field;
const string = api.string;
const number = api.number;

/// What a tool's reply holds at most: of a file its first lines, of a command's output its last.
const max_lines = 2000;
const max_bytes = 50 << 10;

const system =
    \\You are a coding assistant running inside Mote, a coding agent harness. Help users inspect files, run commands, and modify code.
    \\
    \\<tools>
    \\- read: Read file contents
    \\- bash: Execute bash commands (ls, grep, find, etc.)
    \\- edit: Make precise file edits with exact text replacement, including multiple disjoint edits in one call
    \\- write: Create or overwrite files
    \\</tools>
    \\
    \\<rules>
    \\- Use bash for file operations like ls, rg, find
    \\- Use read to examine files instead of cat or sed.
    \\- Use edit for targeted changes. Batch changes to one file in a single call.
    \\- Each edits[].oldText must exactly and uniquely match the original file. Keep matches short and non-overlapping; merge nearby changes without including large unchanged regions.
    \\- Use write only for new files or complete rewrites.
    \\- Be concise in your responses
    \\- Show file paths clearly when working with files
    \\</rules>
    \\
    \\<cwd>
    \\{s}
    \\</cwd>
;

const tools_json =
    \\[{"type":"function","function":{"name":"read","description":"Read the contents of a file. Output is truncated to 2000 lines or 50KB (whichever is hit first). Use offset/limit for large files. When you need the full file, continue with offset until complete.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path to the file to read (relative or absolute)"},"offset":{"type":"number","description":"Line number to start reading from (1-indexed)"},"limit":{"type":"number","description":"Maximum number of lines to read"}},"required":["path"]}}},
    \\{"type":"function","function":{"name":"bash","description":"Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds.","parameters":{"type":"object","properties":{"command":{"type":"string","description":"Shell command to execute"},"timeout":{"type":"number","description":"Timeout in seconds (optional, no default timeout)"}},"required":["command"]}}},
    \\{"type":"function","function":{"name":"edit","description":"Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge them into one edit instead of emitting overlapping edits. Do not include large unchanged regions just to connect distant changes.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path to the file to edit (relative or absolute)"},"edits":{"type":"array","items":{"type":"object","properties":{"oldText":{"type":"string","description":"Exact text for one targeted replacement. It must be unique in the original file and must not overlap with any other edits[].oldText in the same call."},"newText":{"type":"string","description":"Replacement text for this targeted edit."}},"required":["oldText","newText"]},"description":"One or more targeted replacements. Each edit is matched against the original file, not incrementally. Do not include overlapping or nested edits. If two changes touch the same block or nearby lines, merge them into one edit instead."}},"required":["path","edits"]}}},
    \\{"type":"function","function":{"name":"write","description":"Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path to the file to write (relative or absolute)"},"content":{"type":"string","description":"Content to write to the file"}},"required":["path","content"]}}}]
;

/// Ctrl-C stops the reply or the command under way; at the prompt it quits.
var busy: std.atomic.Value(bool) = .init(false);
var interrupted: std.atomic.Value(bool) = .init(false);

fn onInterrupt(_: c_int) callconv(.c) void {
    if (!busy.load(.monotonic)) {
        tui.close();
        c._exit(130);
    }
    interrupted.store(true, .monotonic);
}

extern "c" fn signal(sig: c_int, handler: *const fn (c_int) callconv(.c) void) ?*anyopaque;
extern "c" fn setpgid(pid: c.pid_t, pgid: c.pid_t) c_int;

/// Before the model loads: the box, where there is a terminal, and a greeting. `pack` names the model.
pub fn greet(pack: []const u8) void {
    tui.open(pack);
    os.out("Welcome to Mote\n", .{});
}

/// Talks with whoever is at stdin until it ends.
pub fn run(gpa: std.mem.Allocator, server: *api.Server, pack: []const u8) !void {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    if (c.getcwd(&buf, buf.len) == null) return error.NoWorkingDirectory;
    const cwd = std.mem.sliceTo(&buf, 0);
    const tty = c.isatty(1) != 0;
    var agent = Agent{
        .gpa = gpa,
        .server = server,
        .tools = (try std.json.parseFromSliceLeaky(Value, gpa, tools_json, .{})).array.items,
        .dim = if (tty) "\x1b[2m" else "",
        .bold = if (tty) "\x1b[1m" else "",
        .plain = if (tty) "\x1b[0m" else "",
    };
    try agent.messages.appendSlice(gpa, "[{\"role\":\"system\",\"content\":");
    try http.jsonString(gpa, &agent.messages, try std.fmt.allocPrint(gpa, system, .{cwd}));
    try agent.messages.append(gpa, '}');
    _ = signal(@intFromEnum(c.SIG.INT), onInterrupt);
    os.out("{s} in {s}\n{s}Ctrl-C stops a reply, Ctrl-D quits.\n", .{ pack, cwd, if (tui.on) "Ctrl-J breaks a line, " else "" });
    var status: [160]u8 = undefined;
    var label = pack;
    while (true) {
        if (!tui.on) os.writeAll(1, "\n> ");
        const text = std.mem.trim(u8, (if (tui.on) tui.read(label) else try agent.line()) orelse break, " \t\r\n");
        if (text.len == 0) continue;
        try agent.messages.appendSlice(gpa, ",{\"role\":\"user\",\"content\":");
        try http.jsonString(gpa, &agent.messages, text);
        try agent.messages.append(gpa, '}');
        interrupted.store(false, .monotonic);
        busy.store(true, .monotonic);
        while (try agent.reply()) {}
        busy.store(false, .monotonic);
        label = std.fmt.bufPrint(&status, "{s} · {d:.1}k of {d}k tokens · {d:.0} tok/s", .{
            pack, @as(f64, @floatFromInt(agent.tokens)) / 1000, server.md.ctx / 1000, agent.speed,
        }) catch pack;
    }
    if (!tui.on) os.writeAll(1, "\n");
}

const Agent = struct {
    gpa: std.mem.Allocator,
    server: *api.Server,
    tools: []const Value,
    /// The conversation: a JSON array's text, less its closing bracket.
    messages: std.ArrayList(u8) = .empty,
    input: std.ArrayList(u8) = .empty,
    /// Tool calls so far: the next one's id.
    calls: usize = 0,
    /// The conversation's tokens after the last reply, and the rate that reply came at.
    tokens: usize = 0,
    speed: f64 = 0,
    /// Escape sequences on a terminal, nothing elsewhere.
    dim: []const u8,
    bold: []const u8,
    plain: []const u8,

    /// The next line of stdin, null at its end.
    fn line(self: *Agent) !?[]const u8 {
        self.input.clearRetainingCapacity();
        var byte: [1]u8 = undefined;
        while (c.read(0, &byte, 1) == 1) {
            if (byte[0] == '\n') return self.input.items;
            try self.input.append(self.gpa, byte[0]);
        }
        return if (self.input.items.len > 0) self.input.items else null;
    }

    /// One reply of the model, printed as it comes, and its tool calls run: true when it made some, their results
    /// the next reply's to read.
    fn reply(self: *Agent) !bool {
        var arena = std.heap.ArenaAllocator.init(self.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const server = self.server;
        const doc = try std.mem.concat(a, u8, &.{ self.messages.items, "]" });
        const messages = (try std.json.parseFromSliceLeaky(Value, a, doc, .{})).array.items;
        var ids: std.ArrayList(u32) = .empty;
        try (chat.Renderer{ .gpa = a, .tok = server.tok, .out = &ids }).render(messages, self.tools, .high);
        if (ids.items.len >= server.md.ctx) {
            os.out("the conversation is {d} tokens, the context {d} (--ctx): start again\n", .{ ids.items.len, server.md.ctx });
            return false;
        }
        var turn = (try server.start(ids.items, .{
            .temperature = server.temperature,
            .top_k = server.top_k,
            .top_p = server.top_p,
            .rng = .init(os.nowNs()),
        }, null)).?;
        var parser = try chat.Parser.init(a, server.tok, self.tools, &.{}, true);
        var shown = [2]usize{ 0, 0 };
        while (!interrupted.load(.monotonic)) {
            try parser.feed(try turn.next() orelse break);
            self.show(&parser, &shown);
        }
        try parser.finish();
        self.show(&parser, &shown);
        if (shown[0] + shown[1] > 0) say(&.{ self.plain, "\n" });
        self.tokens = turn.prompt + turn.made;
        self.speed = turn.speed();
        // The box's border has the numbers; without it they go to stderr.
        if (!tui.on) turn.log();

        const m = &self.messages;
        try m.appendSlice(self.gpa, ",{\"role\":\"assistant\",\"content\":");
        try http.jsonString(self.gpa, m, parser.content.items);
        try m.appendSlice(self.gpa, ",\"reasoning_content\":");
        try http.jsonString(self.gpa, m, parser.reasoning.items);
        try m.appendSlice(self.gpa, ",\"tool_calls\":[");
        for (parser.calls.items, self.calls..) |call, id| {
            if (id > self.calls) try m.append(self.gpa, ',');
            try m.print(self.gpa, "{{\"id\":\"call_{d}\",\"type\":\"function\",\"function\":{{\"name\":", .{id});
            try http.jsonString(self.gpa, m, call.name);
            try m.appendSlice(self.gpa, ",\"arguments\":");
            try http.jsonString(self.gpa, m, call.arguments);
            try m.appendSlice(self.gpa, "}}");
        }
        try m.appendSlice(self.gpa, "]}");

        for (parser.calls.items, self.calls..) |call, id| {
            const args = std.json.parseFromSliceLeaky(Value, a, call.arguments, .{}) catch Value.null;
            const what = string(field(args, "command") orelse field(args, "path")) orelse call.arguments;
            say(&.{ self.bold, call.name, self.plain, " ", what[0 .. std.mem.indexOfScalar(u8, what, '\n') orelse what.len], "\n" });
            const result = if (interrupted.load(.monotonic))
                "Operation aborted"
            else if (std.mem.eql(u8, call.name, "read"))
                try read(a, args)
            else if (std.mem.eql(u8, call.name, "bash"))
                try bash(a, args)
            else if (std.mem.eql(u8, call.name, "edit"))
                try edit(a, args)
            else if (std.mem.eql(u8, call.name, "write"))
                try write(a, args)
            else
                try std.fmt.allocPrint(a, "Tool {s} not found", .{call.name});
            // The result's first lines, for whoever watches.
            var end: usize = 0;
            for (0..6) |_| end = if (std.mem.indexOfScalarPos(u8, result, end, '\n')) |n| n + 1 else result.len;
            end = @min(end, 600);
            say(&.{ self.dim, std.mem.trimEnd(u8, result[0..end], "\n"), if (end < result.len) " ..." else "", self.plain, "\n" });
            try m.print(self.gpa, ",{{\"role\":\"tool\",\"tool_call_id\":\"call_{d}\",\"content\":", .{id});
            try http.jsonString(self.gpa, m, result);
            try m.append(self.gpa, '}');
        }
        self.calls += parser.calls.items.len;
        return parser.calls.items.len > 0 and !interrupted.load(.monotonic);
    }

    /// Prints what the parser has that is new: the reasoning dim, then the content.
    fn show(self: *const Agent, p: *const chat.Parser, shown: *[2]usize) void {
        tui.fit();
        if (p.reasoning.items.len > shown[0]) {
            say(&.{ if (shown[0] == 0) self.dim else "", p.reasoning.items[shown[0]..] });
            shown[0] = p.reasoning.items.len;
        }
        if (p.content.items.len > shown[1]) {
            say(&.{ if (shown[1] == 0) self.plain else "", if (shown[1] == 0 and shown[0] > 0) "\n\n" else "", p.content.items[shown[1]..] });
            shown[1] = p.content.items.len;
        }
    }
};

fn say(parts: []const []const u8) void {
    for (parts) |part| os.writeAll(1, part);
}

/// pi's read: the file's lines from `offset` (the first is 1), `limit` of them, as many as the caps allow.
fn read(a: std.mem.Allocator, args: Value) ![]const u8 {
    const path = string(field(args, "path")) orelse return "read needs a path";
    const text = os.readFile(a, path) catch return std.fmt.allocPrint(a, "Could not read {s}", .{path});
    const first: usize = @intFromFloat(@max(1, number(field(args, "offset")) orelse 1));
    const limit: usize = @intFromFloat(std.math.clamp(number(field(args, "limit")) orelse max_lines, 1, max_lines));
    const total = std.mem.count(u8, text, "\n") + @intFromBool(text.len > 0 and text[text.len - 1] != '\n');
    if (first > @max(total, 1)) return std.fmt.allocPrint(a, "Offset {d} is beyond end of file ({d} lines total)", .{ first, total });
    var start: usize = 0;
    for (1..first) |_| start = std.mem.indexOfScalarPos(u8, text, start, '\n').? + 1;
    var end = start;
    var lines: usize = 0;
    while (lines < limit and end < text.len) : (lines += 1) {
        const next = if (std.mem.indexOfScalarPos(u8, text, end, '\n')) |n| n + 1 else text.len;
        if (next - start > max_bytes) {
            // A first line over the cap is cut in it.
            if (lines > 0) break;
            end = start + max_bytes;
            lines = 1;
            break;
        }
        end = next;
    }
    if (end == text.len) return text[start..];
    return std.fmt.allocPrint(a, "{s}\n[Showing lines {d}-{d} of {d}. Use offset={d} to continue.]", .{ text[start..end], first, first + lines - 1, total, first + lines });
}

/// pi's write: the whole file, the directories above it made.
fn write(a: std.mem.Allocator, args: Value) ![]const u8 {
    const path = string(field(args, "path")) orelse return "write needs a path";
    const content = string(field(args, "content")) orelse return "write needs content";
    if (!try save(a, path, content)) return std.fmt.allocPrint(a, "Could not write {s}", .{path});
    return std.fmt.allocPrint(a, "Successfully wrote {d} bytes to {s}", .{ content.len, path });
}

fn save(a: std.mem.Allocator, path: []const u8, bytes: []const u8) !bool {
    const z = try a.dupeSentinel(u8, path, 0);
    os.makeDirs(z);
    const fd = c.open(z, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c.mode_t, 0o644));
    if (fd < 0) return false;
    os.writeAll(fd, bytes);
    return c.close(fd) == 0;
}

/// pi's edit: every `oldText` is found in the file as it is, exactly once and apart from the others, and replaced.
/// As pi does, one edit may come in place of the list, the list as its JSON text, or `oldText` and `newText`
/// beside the path.
fn edit(a: std.mem.Allocator, args: Value) ![]const u8 {
    const path = string(field(args, "path")) orelse return "edit needs a path";
    var edits: std.ArrayList(Value) = .empty;
    var list = field(args, "edits") orelse Value.null;
    if (list == .string) list = std.json.parseFromSliceLeaky(Value, a, list.string, .{}) catch Value.null;
    switch (list) {
        .array => |many| try edits.appendSlice(a, many.items),
        .object => try edits.append(a, list),
        else => {},
    }
    if (field(args, "oldText") != null) try edits.append(a, args);
    if (edits.items.len == 0) return "Edit tool input is invalid. edits must contain at least one replacement.";
    const text = os.readFile(a, path) catch return std.fmt.allocPrint(a, "Could not read {s}", .{path});

    const Span = struct {
        at: usize,
        old: []const u8,
        new: []const u8,

        fn before(_: void, x: @This(), y: @This()) bool {
            return x.at < y.at;
        }
    };
    const spans = try a.alloc(Span, edits.items.len);
    for (edits.items, spans, 0..) |e, *span, i| {
        const old = string(field(e, "oldText")) orelse "";
        const found = if (old.len > 0) std.mem.count(u8, text, old) else 0;
        if (found == 0) return std.fmt.allocPrint(a, "Could not find edits[{d}] in {s}. The oldText must match exactly including all whitespace and newlines.", .{ i, path });
        if (found > 1) return std.fmt.allocPrint(a, "Found {d} occurrences of edits[{d}] in {s}. Each oldText must be unique. Please provide more context to make it unique.", .{ found, i, path });
        span.* = .{ .at = std.mem.indexOf(u8, text, old).?, .old = old, .new = string(field(e, "newText")) orelse "" };
    }
    std.mem.sort(Span, spans, {}, Span.before);
    var out: std.ArrayList(u8) = .empty;
    var done: usize = 0;
    for (spans) |span| {
        if (span.at < done) return std.fmt.allocPrint(a, "Edits overlap in {s}. Merge them into one edit or target disjoint regions.", .{path});
        try out.appendSlice(a, text[done..span.at]);
        try out.appendSlice(a, span.new);
        done = span.at + span.old.len;
    }
    try out.appendSlice(a, text[done..]);
    if (std.mem.eql(u8, out.items, text)) return std.fmt.allocPrint(a, "No changes made to {s}. The replacements produced identical content.", .{path});
    if (!try save(a, path, out.items)) return std.fmt.allocPrint(a, "Could not write {s}", .{path});
    return std.fmt.allocPrint(a, "Successfully replaced {d} block(s) in {s}.", .{ spans.len, path });
}

/// pi's bash: the command under `bash -c` here, its output and errors as one stream, of which the reply holds the
/// end (all of it goes to a file then), and what it exited with when that is not 0. The command has a process group
/// of its own: a timeout or Ctrl-C kills all of it.
fn bash(a: std.mem.Allocator, args: Value) ![]const u8 {
    const command = string(field(args, "command")) orelse return "bash needs a command";
    const timeout = number(field(args, "timeout"));
    const argv = [_:null]?[*:0]const u8{ "bash", "-c", try a.dupeSentinel(u8, command, 0) };
    var fds: [2]c.fd_t = undefined;
    if (c.pipe(&fds) != 0) return "Could not start bash";
    const pid = c.fork();
    if (pid == 0) {
        _ = setpgid(0, 0);
        _ = c.dup2(c.open("/dev/null", .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0)), 0);
        _ = c.dup2(fds[1], 1);
        _ = c.dup2(fds[1], 2);
        _ = c.close(fds[0]);
        _ = c.close(fds[1]);
        _ = c.execve("/bin/bash", &argv, c.environ);
        c._exit(127);
    }
    _ = c.close(fds[1]);
    defer _ = c.close(fds[0]);
    if (pid < 0) return "Could not start bash";

    const t0 = os.nowNs();
    var out: std.ArrayList(u8) = .empty;
    var status: c_int = 0;
    var exited = false;
    var killed: []const u8 = "";
    while (true) {
        // Once the shell is gone only what the pipe already holds is read: something it left running may keep
        // the pipe open.
        var poll = [1]c.pollfd{.{ .fd = fds[0], .events = c.POLL.IN, .revents = 0 }};
        if (c.poll(&poll, 1, if (exited) 0 else 100) > 0) {
            try out.ensureUnusedCapacity(a, 4096);
            const n = c.read(fds[0], out.items.ptr + out.items.len, 4096);
            if (n <= 0) break;
            out.items.len += @intCast(n);
            continue;
        }
        if (exited) break;
        if (killed.len == 0) {
            if (interrupted.load(.monotonic)) {
                killed = "Command aborted";
            } else if (timeout) |t| {
                if (os.msSince(t0) > t * 1000) killed = try std.fmt.allocPrint(a, "Command timed out after {d} seconds", .{t});
            }
            if (killed.len > 0) _ = c.kill(-pid, .KILL);
        }
        exited = c.waitpid(pid, &status, c.W.NOHANG) == pid;
    }
    if (!exited) _ = c.waitpid(pid, &status, 0);

    // The last lines that fit the caps, whole.
    const all = out.items;
    var start = all.len -| max_bytes;
    var lines: usize = 0;
    var at = all.len -| 1;
    while (at > start) : (at -= 1) {
        if (all[at - 1] != '\n') continue;
        lines += 1;
        if (lines == max_lines) start = at;
    }
    if (start > 0 and all[start - 1] != '\n') start = if (std.mem.indexOfScalarPos(u8, all, start, '\n')) |n| n + 1 else start;
    var text: std.ArrayList(u8) = .empty;
    try text.appendSlice(a, if (all.len > 0) all[start..] else "(no output)");
    if (start > 0) {
        const path = try std.fmt.allocPrint(a, "/tmp/mote-bash-{d}.log", .{os.nowNs()});
        _ = try save(a, path, all);
        try text.print(a, "\n\n[Showing the end of the output. Full output: {s}]", .{path});
    }
    const s: u32 = @bitCast(status);
    const code: u32 = if (c.W.IFEXITED(s)) c.W.EXITSTATUS(s) else 128 + (s & 0x7f);
    if (killed.len > 0) try text.print(a, "\n\n{s}", .{killed}) else if (code != 0) try text.print(a, "\n\nCommand exited with code {d}", .{code});
    return text.items;
}
