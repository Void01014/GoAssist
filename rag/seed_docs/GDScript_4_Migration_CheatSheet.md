# GDScript 4 Migration CheatSheet (Godot 3 -> Godot 4.3)
Source: https://docs.godotengine.org/en/stable/tutorials/migrating/upgrading_to_godot_4.html

## Annotations instead of Keywords
- Replace `export var speed = 10` with `@export var speed: float = 10.0`.
- Replace `onready var sprite = $Sprite` with `@onready var sprite: Sprite2D = $Sprite2D`.
- Replace `tool` with `@tool`.

## Coroutines & Signals
- Replace `yield(timer, "timeout")` with `await timer.timeout`.
- Replace `obj.connect("pressed", self, "_on_pressed")` with `obj.pressed.connect(_on_pressed)`.
- Replace `emit_signal("hit", dmg)` with `hit.emit(dmg)`.

## Renamed Nodes & Methods
- `KinematicBody2D` -> `CharacterBody2D` (`velocity` is a built-in property; `move_and_slide()` takes zero arguments).
- `KinematicBody3D` -> `CharacterBody3D`.
- `Spatial` -> `Node3D`.
- `Sprite` -> `Sprite2D`.
- `packed_scene.instance()` -> `packed_scene.instantiate()`.
- `OS.window_size` -> `DisplayServer.window_get_size()` or `get_viewport().get_visible_rect().size`.
