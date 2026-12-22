# Godot 4 Veteran Architecture Cookbook
Source: https://docs.godotengine.org/en/stable/tutorials/best_practices/index.html

## Call Down, Signal Up
Parent nodes configure and call methods down into their children directly (`$Child.setup()`). Child nodes NEVER reach up into ancestors with fragile paths like `get_node("../../HUD/ScoreLabel")`. Instead, children declare typed signals (`signal collected(points: int)`) and emit them (`collected.emit(points)`), letting the parent connect via Godot 4 Callable syntax (`coin.collected.connect(_on_coin_collected)`).

## Tweens vs. Timers vs. AnimationPlayer
Do not write manual `var timer := 0.0; timer += delta` counters in `_process()` for simple flashes, fades, or cooldowns.
- Use `create_tween()` for one-shot code-driven interpolation (`var t := create_tween(); t.tween_property(self, "modulate", Color.WHITE, 0.15)`).
- Use a child `Timer` node (or `await get_tree().create_timer(1.0).timeout`) for repeatable or delayed callbacks.
- Use `AnimationPlayer` for complex keyframed multi-property timelines and method call tracks.

## Custom Resources for Data
Instead of stuffing weapon, enemy, or item stats into untyped dictionaries, define a typed `Resource` class (`class_name WeaponData extends Resource`) with `@export` and `@export_range` fields. Save `.tres` instances and assign them in the Inspector so data is reusable, validated, and decoupled from node lifetimes.

## Scene Composition & Hitbox/Hurtbox
Favor small, reusable child component nodes (`HealthComponent`, `Hitbox`, `Hurtbox`, `State`) over giant monolithic scripts. Pair `Area2D` Hitbox/Hurtbox nodes with dedicated collision layers and masks instead of checking node names everywhere.

## InputMap, get_vector(), and move_toward()
Never poll raw keyboard constants like `Input.is_key_pressed(KEY_W)` for gameplay movement; it breaks rebinding and controllers. Use InputMap actions with `Input.get_vector("move_left", "move_right", "move_up", "move_down")` (automatically normalized for diagonals) or `Input.get_axis()`, and apply crisp acceleration/friction using `velocity.move_toward(...)`.

## Physics Process & Safe Deferred Mutations
Always run `CharacterBody2D`/`CharacterBody3D` movement and `move_and_slide()` inside `func _physics_process(delta: float) -> void:` (never `_process()`), and never redeclare the native `velocity` property. Inside physics callbacks (`body_entered`), mutate collision state with `set_deferred("disabled", true)` or `call_deferred("add_child", ...)` to avoid flushing-query errors.

## TileMapLayer over TileMap
In Godot 4.3+, prefer `TileMapLayer` nodes instead of the deprecated multi-layer `TileMap` node. Each `TileMapLayer` is a clean standalone node in the SceneTree with independent visibility, Y-sorting, and physics layers.

## Resize Shape2D Instead of Scaling Colliders
Never scale a `CollisionShape2D` or `CollisionShape3D` node (`collision_shape.scale *= 2`) to resize a hitbox or platform; non-uniform scaling breaks physics math. Always modify the underlying shape resource (`(col.shape as CircleShape2D).radius = 24.0` or `RectangleShape2D.size`), making sure to mark shared shapes local-to-scene when needed.
