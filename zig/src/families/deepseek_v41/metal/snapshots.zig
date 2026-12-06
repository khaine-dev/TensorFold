//! Kept prompt states on the host: a slot's regions up to its rows, its ids and DSpark taps, restored into any slot.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const kv = @import("kv.zig");

/// One kept state: the slot after `ids` (every row run), and the choice's logits when it ended a prompt.
pub const Entry = struct {
    ids: []u32,
    /// each region's window, pool rows, index key rows and carry, in layer order
    bytes: []u8,
    /// the taps ring: position p's row at p % ring rows
    taps: []u16,
    logits: ?[]f32,
    tick: u64 = 0,

    fn size(e: *const Entry) u64 {
        return e.ids.len * 4 + e.bytes.len + e.taps.len * 2 + if (e.logits) |l| l.len * 4 else 0;
    }

    fn free(e: *Entry, a: std.mem.Allocator) void {
        a.free(e.ids);
        a.free(e.bytes);
        a.free(e.taps);
        if (e.logits) |l| a.free(l);
        a.destroy(e);
    }
};

/// The pool and key rows a state of `len` positions has written at a KV source (and the row it may be filling).
pub fn poolRowsOf(c: *const Config, slot: *const kv.Slot, layer: u32, len: u64) usize {
    const ratio = c.compressRatio(layer);
    if (!slot.regions[layer].owned) return @intCast(std.math.divCeil(u64, @min(len, slot.limit), ratio) catch unreachable);
    return @min(kv.poolRows(c, layer, slot.limit), @as(usize, @intCast(len / ratio)) + 1);
}

/// Every region's bytes a state of `len` positions reads, as (buffer, bytes) runs in order.
fn runs(c: *const Config, slot: *const kv.Slot, len: u64, out: *[4 * 64]Run) []Run {
    var n: usize = 0;
    for (slot.regions, 0..) |r, l| {
        out[n] = .{ .buf = r.window, .off = 0, .len = r.window.length() };
        n += 1;
        if (r.pool) |p| {
            const rows = poolRowsOf(c, slot, @intCast(l), len);
            out[n] = .{ .buf = p, .off = r.pool_off, .len = rows * c.head_dim * 2 };
            out[n + 1] = .{ .buf = r.keys.?, .off = r.keys_off, .len = rows * kv.index_key_bytes };
            n += 2;
        }
        if (r.carry) |k| {
            out[n] = .{ .buf = k, .off = 0, .len = k.length() };
            n += 1;
        }
    }
    return out[0..n];
}

const Run = struct {
    buf: mtl.Buffer,
    off: usize,
    len: usize,

    fn bytes(r: Run) []u8 {
        return r.buf.contents()[r.off..][0..r.len];
    }
};

/// Zeroes what a state of up to `high` positions may have written: a reused slot reads as a new one.
pub fn clear(c: *const Config, slot: *const kv.Slot, high: u64) void {
    var buf: [4 * 64]Run = undefined;
    for (runs(c, slot, high, &buf)) |r| @memset(r.bytes(), 0);
    for (slot.regions) |*r| kv.resetCarry(r, c);
}

/// The bytes `clear` zeroes for a state of up to `high` positions.
pub fn clearedBytes(c: *const Config, slot: *const kv.Slot, high: u64) u64 {
    var buf: [4 * 64]Run = undefined;
    var n: u64 = 0;
    for (runs(c, slot, high, &buf)) |r| n += r.len;
    return n;
}

pub const Store = struct {
    a: std.mem.Allocator,
    /// bytes the entries may hold (0: no prompt cache)
    cap: u64,
    held: u64 = 0,
    tick: u64 = 0,
    entries: std.ArrayList(*Entry) = .empty,

    pub fn deinit(st: *Store) void {
        for (st.entries.items) |e| e.free(st.a);
        st.entries.deinit(st.a);
    }

    pub fn on(st: *const Store) bool {
        return st.cap > 0;
    }

    /// The longest entry that starts `ids`: shorter than them, or as long with the choice's logits.
    pub fn best(st: *Store, ids: []const u32) ?*Entry {
        var out: ?*Entry = null;
        for (st.entries.items) |e| {
            if (e.ids.len > ids.len or !std.mem.eql(u32, e.ids, ids[0..e.ids.len])) continue;
            if (e.ids.len == ids.len and e.logits == null) continue;
            if (out == null or e.ids.len > out.?.ids.len) out = e;
        }
        if (out) |e| {
            st.tick += 1;
            e.tick = st.tick;
        }
        return out;
    }

    /// The slot's state after `ids` kept (the oldest entries make room); one entry a distinct `ids`.
    pub fn save(st: *Store, c: *const Config, slot: *const kv.Slot, ids: []const u32, ring: []const u16, logits: ?[]const f32) !void {
        if (!st.on() or ids.len == 0) return;
        st.tick += 1;
        for (st.entries.items) |e| if (std.mem.eql(u32, e.ids, ids)) {
            e.tick = st.tick;
            if (e.logits != null or logits == null) return;
            const extra: u64 = logits.?.len * 4;
            if (e.size() + extra > st.cap) return;
            while (st.held + extra > st.cap) if (!st.evictExcept(e)) return;
            e.logits = try st.a.dupe(f32, logits.?);
            st.held += extra;
            return;
        };
        var buf: [4 * 64]Run = undefined;
        const rs = runs(c, slot, ids.len, &buf);
        var total: usize = 0;
        for (rs) |r| total += r.len;
        const size = ids.len * 4 + total + ring.len * 2 + if (logits) |l| l.len * 4 else 0;
        if (size > st.cap) return;
        while (st.held + size > st.cap) st.evict();
        const e = try st.a.create(Entry);
        errdefer st.a.destroy(e);
        e.* = .{ .ids = try st.a.dupe(u32, ids), .bytes = undefined, .taps = undefined, .logits = null, .tick = st.tick };
        errdefer st.a.free(e.ids);
        e.bytes = try st.a.alloc(u8, total);
        errdefer st.a.free(e.bytes);
        var at: usize = 0;
        for (rs) |r| {
            @memcpy(e.bytes[at..][0..r.len], r.bytes());
            at += r.len;
        }
        e.taps = try st.a.dupe(u16, ring);
        errdefer st.a.free(e.taps);
        if (logits) |l| e.logits = try st.a.dupe(f32, l);
        try st.entries.append(st.a, e);
        st.held += e.size();
    }

    /// The entry's state into `slot` (cleared first up to `high`, its old rows) and its taps into `ring`.
    pub fn restore(_: *const Store, c: *const Config, e: *const Entry, slot: *const kv.Slot, high: u64, ring: []u16) void {
        clear(c, slot, high);
        var buf: [4 * 64]Run = undefined;
        var at: usize = 0;
        for (runs(c, slot, e.ids.len, &buf)) |r| {
            @memcpy(r.bytes(), e.bytes[at..][0..r.len]);
            at += r.len;
        }
        @memcpy(ring, e.taps);
    }

    fn evict(st: *Store) void {
        _ = st.evictExcept(null);
    }

    fn evictExcept(st: *Store, keep: ?*const Entry) bool {
        var old: ?usize = null;
        for (st.entries.items, 0..) |e, i| {
            if (keep != null and e == keep.?) continue;
            if (old == null or e.tick < st.entries.items[old.?].tick) old = i;
        }
        const idx = old orelse return false;
        const e = st.entries.swapRemove(idx);
        st.held -= e.size();
        e.free(st.a);
        return true;
    }
};

test "attaching logits to an existing snapshot entry evicts older entries and never overflows cap" {
    const a = std.testing.allocator;
    var st: Store = .{ .a = a, .cap = 64 };
    defer st.deinit();

    const e1 = try a.create(Entry);
    e1.* = .{ .ids = try a.dupe(u32, &.{ 1, 2 }), .bytes = try a.alloc(u8, 20), .taps = try a.alloc(u16, 2), .logits = null, .tick = 1 };
    try st.entries.append(a, e1);
    st.held += e1.size(); // 32 B

    const e2 = try a.create(Entry);
    e2.* = .{ .ids = try a.dupe(u32, &.{ 3, 4 }), .bytes = try a.alloc(u8, 20), .taps = try a.alloc(u16, 2), .logits = null, .tick = 2 };
    try st.entries.append(a, e2);
    st.held += e2.size(); // 64 B total

    const logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 }; // 16 B -> e2 becomes 48 B; e1 must be evicted
    const dummy_slot: kv.Slot = undefined;
    const dummy_cfg: Config = undefined;
    try st.save(&dummy_cfg, &dummy_slot, &.{ 3, 4 }, &.{}, &logits);
    try std.testing.expectEqual(@as(usize, 1), st.entries.items.len);
    try std.testing.expectEqual(@as(u64, 48), st.held);
    try std.testing.expect(st.held <= st.cap);
    try std.testing.expect(st.entries.items[0].logits != null);

    // Oversized logits on a single entry are skipped cleanly without overflowing cap.
    const e3 = try a.create(Entry);
    e3.* = .{ .ids = try a.dupe(u32, &.{5}), .bytes = try a.alloc(u8, 4), .taps = try a.alloc(u16, 0), .logits = null, .tick = 3 };
    try st.entries.append(a, e3);
    st.held += e3.size(); // 56 B total
    var huge: [20]f32 = @splat(0); // 80 B > cap (64 B)
    try st.save(&dummy_cfg, &dummy_slot, &.{5}, &.{}, &huge);
    try std.testing.expect(e3.logits == null);
    try std.testing.expect(st.held <= st.cap);
}
