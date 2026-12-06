//! A release checkpoint folder on this Mac: config, kernels, mapped weights, DSpark, Engram rows; the served model.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const pipelines = @import("pipelines.zig");
const model_weights = @import("model_weights.zig");
const dspark = @import("dspark.zig");
const rope = @import("rope.zig");
const scratch = @import("scratch.zig");
const forward = @import("forward.zig");
const round_prof = @import("round_clock_prof.zig");
const serve = @import("serve.zig");
const target_ = @import("target.zig");
const vision = @import("vision.zig");
const vw = @import("vision_weights.zig");
const pool = @import("pool.zig");
const pool_bufs = @import("pool_bufs.zig");
const kv = @import("kv.zig");

const Config = host.config.Config;
const eh = host.engram_host;
const er = host.engram_rows;
const environment = @import("sys").environment;
const Allocator = std.mem.Allocator;

/// The drafts of a pass after a window that verified the checkpoint's whole block (TF_DSV41_DSPARK_BLOCK's default).
pub const default_block = 7;

/// The files a boot reads beside the shards: the Engram token map (here or under TF_DSV41_ASSETS).
pub const token_map = "engram-token-map.bin";

/// Default Engram record cache per layer when TF_DSV41_ENGRAM_CACHE is unset and spare RAM is tight.
pub const default_engram_cache: u32 = 4194304;
/// Default prompt cache floor when --prompt-cache-gib is unset and spare RAM is tight.
pub const default_prompt_cache: u64 = 4 << 30;
/// Conservative host bytes per cached Engram record (264 B payload plus map and LRU overhead).
const engram_bytes_per_record: u64 = 320;
const gib: u64 = 1 << 30;

pub const Options = struct {
    slots: u32 = 4,
    /// positions a slot holds (null: 262,144, at most the checkpoint's)
    context: ?u64 = null,
    drafts: bool = true,
    /// host prompt-cache budget in bytes (null: scaled from spare RAM above weights, floored at 4 GiB)
    cache_bytes: ?u64 = null,
    /// a checkpoint of the release's format at other shapes (TF_DSV41_SMALL=1: the smoke test's tiny model)
    small: bool = false,
    /// TF_DSV41_ROUND_PROF: time each decode round and log a summary
    round_prof: bool = false,
    /// Engram row shards (null: TF_DSV41_ENGRAM_DIR, else the config's engram_table_dir beside the checkpoint)
    engram_dir: ?[]const u8 = null,
    /// prompts a chunk at a time between the other streams' rounds (serve.Options.steps)
    steps: bool = false,
    /// --decode-share (serve.Options.decode_share)
    decode_share: ?f64 = null,
    /// --vision: load the checkpoint's image tower (its tensors read beside the backbone)
    vision: bool = false,
    /// a request's image tokens in all, and its images (--vision-image-tokens, --vision-max-images)
    image_tokens: u32 = 4096,
    max_images: u32 = 4,
    /// TF_DSV41_POOL_TOKENS: positions every slot shares (null: `context` positions a slot)
    pool_tokens: ?u64 = null,
};

/// The family's queue: Metal 4 under TF_METAL4=1, or by default when `metal4` holds, else Metal 3; the same kernels.
pub fn openQueue(device: mtl.Device, metal4: bool) !mtl.Queue {
    if (!try environment.read(bool, "TF_METAL4", metal4)) return device.queue();
    if (device.queue4()) |q| {
        std.log.info("dsv41 metal: Metal 4 command queue", .{});
        return q;
    } else |_| std.log.warn("dsv41 metal: TF_METAL4=1 but this Mac has no Metal 4 queue; Metal 3 it is", .{});
    return device.queue();
}

/// Everything a served model borrows, owned here and closed after the model's target and pass.
pub const Boot = struct {
    a: Allocator,
    c: Config,
    device: mtl.Device,
    queue: mtl.Queue,
    p: pipelines.Pipelines,
    w: *model_weights.Model,
    ds: ?dspark.Weights = null,
    tables: rope.Tables,
    s: scratch.Scratch,
    map_bytes: []align(4) u8 = &.{},
    lbuf: [eh.max_layers]u32 = undefined,
    eng: eh.Host = undefined,
    rows: ?*er.Rows = null,
    kit: ?vision.Kit = null,
    vw: ?vw.Weights = null,

    /// The checkpoint in `dir` loaded and served by a `serve.Metal` (the caller's `serve_lanes.Served` closes it).
    pub fn open(a: Allocator, io: std.Io, dir: []const u8, o: Options) !*serve.Metal {
        const b = try a.create(Boot);
        errdefer a.destroy(b);
        b.a = a;
        b.ds = null;
        b.map_bytes = &.{};
        b.rows = null;
        b.kit = null;
        b.vw = null;
        b.c = try readConfig(a, io, dir, o.small);
        const c = &b.c;
        const blocks = try blocksOf(c.dspark_block);
        c.dspark_block = blocks.wide;
        const context: u32 = @intCast(@min(o.context orelse 262144, c.rope.max_positions));
        var why: []const u8 = pool.name;
        var why_buf: [320]u8 = undefined;
        const ps = pool.setting(o.pool_tokens, o.slots, context, &why, &why_buf) catch |e| {
            std.log.err("dsv41 metal: {s}", .{why});
            return e;
        };
        const limit: u32 = if (ps) |x| x.window else context;
        b.device = try mtl.Device.init();
        errdefer b.device.deinit();
        b.queue = try openQueue(b.device, b.device.hasMetal4());
        errdefer b.queue.deinit();
        b.p = try pipelines.Pipelines.load(a, b.device, c);
        errdefer b.p.deinit();
        var pack = try host.pack.Pack.open(a, io, dir);
        defer pack.deinit();
        b.w = try model_weights.Model.load(a, io, b.device, b.queue, &pack, c, null);
        errdefer b.w.deinit();
        if (ps) |x| try fits(b.device, c, x, o.slots);
        if (o.drafts and c.mtp_layers > 0) b.ds = try dspark.loadWeights(a, io, b.device, &pack, c);
        errdefer if (b.ds) |*w| w.deinit();
        try b.loadVision(io, dir, &pack, o);
        errdefer b.closeVision();
        b.tables = try rope.Tables.init(b.device, c, limit);
        errdefer b.tables.deinit();
        b.s = try scratch.Scratch.init(b.device, c, limit);
        errdefer b.s.deinit();
        const ram = mtl.ResidencySet.totalRam() orelse 0;
        const working_set = b.device.maxWorkingSet();
        const used_gpu = b.device.allocated();
        const cache_bytes = o.cache_bytes orelse defaultPromptCache(ram, working_set, used_gpu);
        const lookup = try b.engram(io, dir, o, ram, working_set, used_gpu, cache_bytes);
        errdefer b.closeEngram();
        const r = b.w.report();
        var seat_buf: [256]u8 = undefined;
        const seats = pool.seatWords(&seat_buf, o.slots, limit, ps, pool_bufs.bytesPerBlock(c));
        std.log.info("dsv41 metal: {d} layers, {d} shards ({d} MiB mapped, {d} MiB copied), {s}, DSpark {s}", .{ c.layers, r.shards, r.shard_bytes >> 20, r.arena_bytes >> 20, seats, if (b.ds != null) "on" else "off" });
        const env: target_.Env = .{ .device = b.device, .queue = b.queue, .c = c, .p = &b.p, .tables = &b.tables, .s = &b.s, .model = b.w.view(), .lookup = lookup, .vision = if (b.vw) |*w| .{ .kit = &b.kit.?, .w = w } else null };
        const ceiling = safeCeiling(ram, working_set);
        return serve.Metal.open(a, .{ .env = env, .top = &b.w.top, .dspark = if (b.ds) |*w| w else null, .owner = .{ .ctx = b, .close = close }, .resident = if (b.w.resident) |*wr| wr else null, .images = if (b.vw != null) .{ .io = io, .tokens = o.image_tokens, .count = o.max_images } else null }, .{ .slots = o.slots, .limit = limit, .drafts = o.drafts, .cache_bytes = cache_bytes, .limit_bytes = if (ceiling > 0) ceiling else null, .steps = o.steps, .decode_share = o.decode_share, .gpu_chain = try environment.read(bool, "TF_DSV41_MARKOV_GPU", true), .narrow = blocks.narrow, .round_prof = o.round_prof, .pool = ps, .identity = try identity(a, io, dir, b.device, b.ds != null) });
    }

    /// The tower's kernels and weights, and each layer's image routing bias attached to the backbone's layers.
    fn loadVision(b: *Boot, io: std.Io, dir: []const u8, pack: *const host.pack.Pack, o: Options) !void {
        if (!o.vision) return;
        if (!vw.Weights.present(pack)) {
            std.log.err("dsv41 metal: --vision, but {s} has no vision tower (no vision.* tensors)", .{dir});
            return error.NoVisionTower;
        }
        const path = try std.fs.path.join(b.a, &.{ dir, "config.json" });
        defer b.a.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, b.a, .limited(1 << 24));
        defer b.a.free(text);
        const cfg = (try vision.Config.parse(b.a, text, b.c.hidden)) orelse vision.Config{ .out_dim = b.c.hidden };
        b.kit = try vision.Kit.load(b.device);
        errdefer b.closeVision();
        b.vw = try vw.Weights.load(b.a, io, b.device, pack, cfg, b.c.layers, b.c.experts);
        for (b.w.layers, b.vw.?.bias_vl) |*l, r| l.gate_bvl = r;
        std.log.info("dsv41 metal: vision tower on ({d} blocks of {d}, patches of {d}, up to {d} tokens an image)", .{ cfg.layers, cfg.dim, cfg.patch, cfg.max_tokens });
    }

    fn closeVision(b: *Boot) void {
        if (b.vw) |*w| w.deinit();
        if (b.kit) |*k| k.deinit();
        b.vw = null;
        b.kit = null;
    }

    /// TF_DSV41_DSPARK_BLOCK's passes: `wide` after a window of the checkpoint's block, else `narrow` (0: all wide).
    pub fn blocksOf(checkpoint: u32) !struct { wide: u32, narrow: u32 } {
        const n = try environment.read(u32, "TF_DSV41_DSPARK_BLOCK", default_block);
        if (n >= pipelines.max_rows) return error.DsparkBlock;
        if (n == 0 or n == checkpoint) return .{ .wide = checkpoint, .narrow = 0 };
        return if (n > checkpoint) .{ .wide = n, .narrow = checkpoint } else .{ .wide = n, .narrow = 0 };
    }

    /// What a stored cost table is specific to: the chip, the config, the weight index and whether DSpark is loaded.
    fn identity(a: Allocator, io: std.Io, dir: []const u8, device: mtl.Device, drafts: bool) !u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.span(device.name()));
        h.update(&.{@intFromBool(drafts)});
        for ([_][]const u8{ "config.json", "model.safetensors.index.json" }) |name| {
            const path = try std.fs.path.join(a, &.{ dir, name });
            defer a.free(path);
            const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 26)) catch continue;
            defer a.free(bytes);
            h.update(bytes);
        }
        return h.final() | 1;
    }

    /// The pool and the slots' own rings beside what the weights hold, against the GPU's working set; refused by name.
    fn fits(device: mtl.Device, c: *const Config, s: pool.Setting, slots: u32) !void {
        const seat = 2 * @as(u64, kv.windowSlots(c)) * c.head_dim * 2 * c.layers + kv.tapBytes(c);
        const need = @as(u64, s.blocks) * pool_bufs.bytesPerBlock(c) + slots * seat;
        var buf: [320]u8 = undefined;
        if (pool.tooLarge(&buf, s.tokens, need, device.allocated(), device.maxWorkingSet())) |why| {
            std.log.err("dsv41 metal: {s}", .{why});
            return error.PoolTooLarge;
        }
    }

    fn readConfig(a: Allocator, io: std.Io, dir: []const u8, small: bool) !Config {
        if (!small) return Config.read(a, io, dir);
        const path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
        defer a.free(bytes);
        return Config.parseShapes(a, bytes);
    }

    /// The Engram hashes (the canonical token map) and the packed row shards; null without Engram layers.
    fn engram(b: *Boot, io: std.Io, dir: []const u8, o: Options, ram: u64, working_set: u64, used_gpu: u64, cache_bytes: u64) !?forward.Lookup {
        const c = &b.c;
        if (c.engram_layers.len == 0) return null;
        const assets = try environment.path("TF_DSV41_ASSETS", environment.Process.get(.{}, "TF_DSV41_ASSETS")) orelse dir;
        const path = try std.fs.path.join(b.a, &.{ assets, token_map });
        defer b.a.free(path);
        b.map_bytes = std.Io.Dir.cwd().readFileAllocOptions(io, path, b.a, .limited(1 << 26), .@"4", null) catch |e| {
            std.log.err("dsv41 metal: the Engram token map {s} ({t}): put it beside the checkpoint or under TF_DSV41_ASSETS", .{ path, e });
            return error.EngramTokenMap;
        };
        errdefer b.a.free(b.map_bytes);
        b.eng = try eh.Host.load(b.map_bytes, c.engram_heads, c.engram_pad, c.engram_vocab, &b.lbuf);
        const rows_dir = try b.rowsDir(dir, o);
        defer b.a.free(rows_dir);
        // a boot that serves Engram layers proves the tables match the release: the manifest, headers, sampled rows
        const full = try engramVerifyFull(environment.Process.get(.{}, "TF_DSV41_ENGRAM_VERIFY"));
        const em = host.engram_manifest;
        const ck = em.check(b.a, io, dir, rows_dir, full) catch |e| {
            switch (e) {
                error.EngramManifestMissing => std.log.err("dsv41 metal: no {s} beside the Engram tables {s}: run tf-dsv41-engram-pack pack", .{ em.filename, rows_dir }),
                error.EngramManifestBad => std.log.err("dsv41 metal: the Engram manifest {s}/{s} is missing or unreadable", .{ rows_dir, em.filename }),
                error.EngramSourceMismatch => std.log.err("dsv41 metal: the release no longer matches the Engram tables in {s}: the shards moved or changed", .{rows_dir}),
                error.EngramShardCorrupt => std.log.err("dsv41 metal: an Engram table in {s} is corrupt or does not match its manifest", .{rows_dir}),
                error.EngramSampleMismatch => std.log.err("dsv41 metal: an Engram table in {s} differs from the release shards on a sampled row", .{rows_dir}),
                else => std.log.err("dsv41 metal: the Engram tables in {s} cannot be verified ({s})", .{ rows_dir, @errorName(e) }),
            }
            return e;
        };
        std.log.info("dsv41 metal: Engram tables checked against the release ({d} sampled rows{s})", .{ ck.samples, if (full) " and every byte" else "" });
        var max_rows: u64 = 0;
        for (c.engram_rows) |n| max_rows = @max(max_rows, n);
        const auto_cap = defaultEngramCache(ram, working_set, used_gpu, cache_bytes, b.eng.layer_ids.len, max_rows);
        const cap = try environment.read(u32, "TF_DSV41_ENGRAM_CACHE", auto_cap);
        b.rows = try er.Rows.open(b.a, rows_dir, 0, 1, b.eng.layer_ids, cap);
        std.log.info("dsv41 metal: Engram rows from {s} ({d} records a layer cached)", .{ rows_dir, cap });
        return .{ .a = b.a, .host = &b.eng, .source = b.rows.?.source(), .stats = &b.rows.?.stats };
    }

    /// The row shards' folder: the option, TF_DSV41_ENGRAM_DIR, else engram_table_dir (relative to the checkpoint).
    fn rowsDir(b: *Boot, dir: []const u8, o: Options) ![]u8 {
        if (o.engram_dir) |d| return b.a.dupe(u8, d);
        if (try environment.path("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"))) |v| return b.a.dupe(u8, v);
        const t = b.c.engram_table_dir.items();
        if (t.len == 0) return error.EngramRowsUnset;
        if (std.fs.path.isAbsolute(t)) return b.a.dupe(u8, t);
        return std.fs.path.join(b.a, &.{ dir, t });
    }

    fn closeEngram(b: *Boot) void {
        if (b.rows) |r| r.close();
        b.rows = null;
        if (b.map_bytes.len > 0) b.a.free(b.map_bytes);
        b.map_bytes = &.{};
    }

    fn close(ctx: *anyopaque) void {
        const b: *Boot = @ptrCast(@alignCast(ctx));
        b.closeEngram();
        b.s.deinit();
        b.tables.deinit();
        if (b.ds) |*w| w.deinit();
        b.closeVision();
        b.w.deinit();
        b.p.deinit();
        round_prof.forget();
        b.queue.deinit();
        b.device.deinit();
        b.a.destroy(b);
    }
};

/// TF_DSV41_ENGRAM_VERIFY as environment.zig validates it: unset/blank/"sample" -> false, "full" -> true.
pub fn engramVerifyFull(raw: ?[]const u8) error{BadEngramVerify}!bool {
    const t = std.mem.trim(u8, raw orelse "", " \t\r\n");
    if (t.len == 0 or std.ascii.eqlIgnoreCase(t, "sample")) return false;
    if (std.ascii.eqlIgnoreCase(t, "full")) return true;
    return error.BadEngramVerify;
}

/// Safe memory ceiling for host-side caches: working set on large unified-memory Macs, else 70% of RAM.
pub fn safeCeiling(ram: u64, working_set: u64) u64 {
    if (ram == 0) return 0;
    const share = ram / 100 * mtl.ResidencySet.share_percent;
    if (working_set == 0) return share;
    const large = ram >= 256 * gib;
    const mac_floor = if (large) ram -| (48 * gib) else share;
    return @min(working_set, @max(share, mac_floor));
}

/// Automatic prompt-cache budget: scales up to 64 GiB on 512 GiB unified memory, keeping 4 GiB floor elsewhere.
pub fn defaultPromptCache(ram: u64, working_set: u64, used_gpu: u64) u64 {
    const ceil = safeCeiling(ram, working_set);
    const spare = ceil -| used_gpu -| (16 * gib);
    return @max(default_prompt_cache, @min(64 * gib, spare / 4));
}

/// Automatic per-layer Engram record cache: uses half the spare RAM below safeCeiling, capped by table rows.
pub fn defaultEngramCache(ram: u64, working_set: u64, used_gpu: u64, cache_bytes: u64, layers: usize, max_rows: u64) u32 {
    if (layers == 0 or ram == 0) return default_engram_cache;
    const ceil = safeCeiling(ram, working_set);
    const spare = ceil -| used_gpu -| cache_bytes -| (16 * gib);
    const per_layer = (spare / 2) / @as(u64, layers);
    const computed = per_layer / engram_bytes_per_record;
    const capped = if (max_rows > 0) @min(computed, max_rows) else computed;
    return @intCast(@min(@as(u64, std.math.maxInt(u32)), @max(@as(u64, default_engram_cache), capped)));
}

test "TF_DSV41_ENGRAM_VERIFY accepts sample/full words and rejects invalid values" {
    try std.testing.expect(!try engramVerifyFull(null));
    try std.testing.expect(!try engramVerifyFull("  "));
    try std.testing.expect(!try engramVerifyFull("sample"));
    try std.testing.expect(try engramVerifyFull("full"));
    try std.testing.expect(try engramVerifyFull(" FULL \n"));
    try std.testing.expectError(error.BadEngramVerify, engramVerifyFull("1"));
    try std.testing.expectError(error.BadEngramVerify, engramVerifyFull("yes"));
}

test "512 GiB M5 Ultra auto-sizes prompt and Engram caches well above the 256 GiB defaults" {
    const ram512 = 512 * gib;
    const ws512 = 453 * gib;
    const used = 290 * gib;
    const prompt_cap = defaultPromptCache(ram512, ws512, used);
    try std.testing.expect(prompt_cap >= 32 * gib and prompt_cap <= 64 * gib);
    const engram_cap = defaultEngramCache(ram512, ws512, used, prompt_cap, 2, 384_016_682);
    try std.testing.expect(engram_cap > 80_000_000 and engram_cap <= 384_016_682);
    // Small or unknown RAM keeps the existing conservative defaults.
    try std.testing.expectEqual(default_prompt_cache, defaultPromptCache(0, 0, 0));
    try std.testing.expectEqual(default_engram_cache, defaultEngramCache(0, 0, 0, 0, 2, 384_016_682));
    try std.testing.expectEqual(default_engram_cache, defaultEngramCache(256 * gib, 222 * gib, 210 * gib, 4 * gib, 2, 384_016_682));
}
