@tool
extends EditorPlugin

const HOST := "127.0.0.1"
const PORT := 6543
const PROTOCOL_VERSION := "1.0"
const GoAssistDock := preload("res://addons/goassist_bridge/goassist_dock.gd")

var _server: TCPServer = TCPServer.new()
var _clients: Array[StreamPeerTCP] = []
var _buffers: Dictionary = {}
var _dock: VBoxContainer = null


func _enter_tree() -> void:
	_dock = GoAssistDock.new()
	_dock.test_connection_requested.connect(_on_dock_test_requested)
	add_control_to_dock(DOCK_SLOT_RIGHT_UL, _dock)

	var err := _server.listen(PORT, HOST)
	if err != OK:
		push_error("[GoAssist] Failed to listen on %s:%d (error=%d)" % [HOST, PORT, err])
		_dock.set_bridge_status("Listen Error (%d)" % err, PORT, false)
		_dock.append_log("startup", "Failed to bind port %d" % PORT, false)
		return

	_dock.set_bridge_status("Listening on :%d" % PORT, PORT, false)
	_dock.append_log("startup", "TCP JSON-RPC bridge ready on %s:%d" % [HOST, PORT], true)
	set_process(true)


func _exit_tree() -> void:
	set_process(false)
	for client in _clients:
		client.disconnect_from_host()
	_clients.clear()
	_buffers.clear()
	if _server.is_listening():
		_server.stop()
	if _dock != null:
		remove_control_from_docks(_dock)
		_dock.queue_free()
		_dock = null


func _process(_delta: float) -> void:
	if not _server.is_listening():
		return

	while _server.is_connection_available():
		var peer := _server.take_connection()
		if peer != null:
			peer.set_no_delay(true)
			_clients.append(peer)
			_buffers[peer.get_instance_id()] = ""
			if _dock:
				_dock.set_bridge_status("Connected (%d client)" % _clients.size(), PORT, true)
				_dock.append_log("client", "Client connected", true)

	var active_clients: Array[StreamPeerTCP] = []
	for client in _clients:
		client.poll()
		var status := client.get_status()
		if status == StreamPeerTCP.STATUS_NONE or status == StreamPeerTCP.STATUS_ERROR:
			_buffers.erase(client.get_instance_id())
			continue

		if status == StreamPeerTCP.STATUS_CONNECTED:
			var available := client.get_available_bytes()
			if available > 0:
				var chunk := client.get_utf8_string(available)
				var peer_id := client.get_instance_id()
				var buf: String = str(_buffers.get(peer_id, "")) + chunk
				while buf.find("\n") != -1:
					var newline_idx := buf.find("\n")
					var line := buf.substr(0, newline_idx).strip_edges()
					buf = buf.substr(newline_idx + 1)
					if not line.is_empty():
						var response := _handle_raw_request(line)
						var payload := (JSON.stringify(response) + "\n").to_utf8_buffer()
						client.put_data(payload)
				_buffers[peer_id] = buf

		active_clients.append(client)

	if active_clients.size() != _clients.size():
		_clients = active_clients
		if _dock:
			if _clients.is_empty():
				_dock.set_bridge_status("Listening on :%d" % PORT, PORT, false)
			else:
				_dock.set_bridge_status("Connected (%d client)" % _clients.size(), PORT, true)


func _on_dock_test_requested() -> void:
	var result := _cmd_ping()
	if _dock:
		_dock.append_log("ping", "Godot %s | Scene: %s" % [result.get("engine_version", "?"), result.get("active_scene", "none")], true)


func _handle_raw_request(raw_line: String) -> Dictionary:
	var json := JSON.new()
	var parse_err := json.parse(raw_line)
	if parse_err != OK or typeof(json.data) != TYPE_DICTIONARY:
		return _rpc_error(null, -32700, "Parse error: invalid JSON payload")

	var req: Dictionary = json.data
	var req_id = req.get("id", null)
	var method := str(req.get("method", ""))
	var params: Dictionary = req.get("params", {}) if typeof(req.get("params", {})) == TYPE_DICTIONARY else {}

	var outcome: Dictionary = _dispatch(method, params)
	if outcome.has("error"):
		var err_obj: Dictionary = outcome["error"]
		if _dock:
			_dock.append_log(method, str(err_obj.get("message", "error")), false)
		return _rpc_error(req_id, int(err_obj.get("code", -32000)), str(err_obj.get("message", "Unknown error")))

	if _dock:
		_dock.append_log(method, "ok", true)
	return {
		"jsonrpc": "2.0",
		"id": req_id,
		"result": outcome.get("result", {}),
	}


func _rpc_error(req_id, code: int, message: String) -> Dictionary:
	return {
		"jsonrpc": "2.0",
		"id": req_id,
		"error": {
			"code": code,
			"message": message,
		},
	}


func _dispatch(method: String, params: Dictionary) -> Dictionary:
	match method:
		"ping":
			return {"result": _cmd_ping()}
		"get_scene_tree":
			return _cmd_get_scene_tree()
		"create_node":
			return _cmd_create_node(params)
		"set_node_property":
			return _cmd_set_node_property(params)
		"attach_script":
			return _cmd_attach_script(params)
		"connect_signal":
			return _cmd_connect_signal(params)
		"list_project_files":
			return _cmd_list_project_files(params)
		_:
			return {"error": {"code": -32601, "message": "Method not found: %s" % method}}


func _cmd_ping() -> Dictionary:
	var ver := Engine.get_version_info()
	var version_str := "%d.%d.%d" % [int(ver.get("major", 4)), int(ver.get("minor", 0)), int(ver.get("patch", 0))]
	var scene_root := get_editor_interface().get_edited_scene_root()
	var active_scene := scene_root.scene_file_path if scene_root != null else ""
	return {
		"status": "ok",
		"engine": "godot",
		"engine_version": version_str,
		"protocol_version": PROTOCOL_VERSION,
		"active_scene": active_scene,
		"has_edited_scene": scene_root != null,
		"host": HOST,
		"port": PORT,
	}


func _cmd_get_scene_tree() -> Dictionary:
	var scene_root := get_editor_interface().get_edited_scene_root()
	if scene_root == null:
		return {
			"result": {
				"has_scene": false,
				"scene_path": "",
				"root": null,
			}
		}
	return {
		"result": {
			"has_scene": true,
			"scene_path": scene_root.scene_file_path,
			"root": _serialize_node(scene_root, scene_root),
		}
	}


func _serialize_node(node: Node, scene_root: Node) -> Dictionary:
	var rel_path := "." if node == scene_root else str(scene_root.get_path_to(node))
	var script_res = node.get_script()
	var script_path := ""
	if script_res != null and script_res is Resource:
		script_path = script_res.resource_path

	var props: Dictionary = {}
	for prop_name in ["position", "rotation", "scale", "visible", "text", "wait_time", "one_shot", "autostart", "disabled", "collision_layer", "collision_mask"]:
		var val = node.get(prop_name)
		if val != null:
			props[prop_name] = _serialize_value(val)

	var children: Array[Dictionary] = []
	for child in node.get_children():
		if child is Node:
			children.append(_serialize_node(child, scene_root))

	return {
		"name": str(node.name),
		"type": node.get_class(),
		"path": rel_path,
		"script": script_path,
		"properties": props,
		"children": children,
	}


func _resolve_node(scene_root: Node, node_path: String) -> Node:
	if node_path.is_empty() or node_path == "." or node_path == str(scene_root.name):
		return scene_root
	var clean_path := node_path
	if clean_path.begins_with("./"):
		clean_path = clean_path.substr(2)
	return scene_root.get_node_or_null(NodePath(clean_path))


func _cmd_create_node(params: Dictionary) -> Dictionary:
	var scene_root := get_editor_interface().get_edited_scene_root()
	if scene_root == null:
		return {"error": {"code": -32001, "message": "No edited scene is currently open in Godot."}}

	var parent_path := str(params.get("parent_path", "."))
	var node_type := str(params.get("node_type", ""))
	var node_name := str(params.get("node_name", ""))
	var properties: Dictionary = params.get("properties", {}) if typeof(params.get("properties", {})) == TYPE_DICTIONARY else {}

	if node_type.is_empty() or node_name.is_empty():
		return {"error": {"code": -32602, "message": "node_type and node_name are required."}}
	if not ClassDB.class_exists(node_type) or not ClassDB.can_instantiate(node_type):
		return {"error": {"code": -32602, "message": "Invalid or non-instantiable Godot 4 node_type: %s" % node_type}}

	var parent := _resolve_node(scene_root, parent_path)
	if parent == null:
		return {"error": {"code": -32002, "message": "Parent node not found: %s" % parent_path}}

	var instance = ClassDB.instantiate(node_type)
	if instance == null or not (instance is Node):
		return {"error": {"code": -32602, "message": "Class %s is not a Node." % node_type}}

	var new_node: Node = instance
	new_node.name = node_name

	var undo_redo := get_undo_redo()
	undo_redo.create_action("GoAssist: Create %s (%s)" % [node_name, node_type])
	undo_redo.add_do_method(parent, "add_child", new_node, true)
	undo_redo.add_do_property(new_node, "owner", scene_root)
	undo_redo.add_do_reference(new_node)
	for prop_key in properties.keys():
		var prop_str := str(prop_key)
		var decoded_val = _deserialize_value(properties[prop_key])
		undo_redo.add_do_property(new_node, prop_str, decoded_val)
	undo_redo.add_undo_method(parent, "remove_child", new_node)
	undo_redo.commit_action()

	var rel_path := str(scene_root.get_path_to(new_node))
	return {
		"result": {
			"created": true,
			"node_name": str(new_node.name),
			"node_type": node_type,
			"node_path": rel_path,
			"owner_set": new_node.owner == scene_root,
		}
	}


func _cmd_set_node_property(params: Dictionary) -> Dictionary:
	var scene_root := get_editor_interface().get_edited_scene_root()
	if scene_root == null:
		return {"error": {"code": -32001, "message": "No edited scene is currently open in Godot."}}

	var node_path := str(params.get("node_path", ""))
	var prop_name := str(params.get("property_name", ""))
	if node_path.is_empty() or prop_name.is_empty() or not params.has("value"):
		return {"error": {"code": -32602, "message": "node_path, property_name, and value are required."}}

	var target := _resolve_node(scene_root, node_path)
	if target == null:
		return {"error": {"code": -32002, "message": "Target node not found: %s" % node_path}}

	var has_prop := false
	for prop_info in target.get_property_list():
		if str(prop_info.get("name", "")) == prop_name:
			has_prop = true
			break
	if not has_prop:
		return {"error": {"code": -32602, "message": "Property '%s' does not exist on %s (%s)." % [prop_name, node_path, target.get_class()]}}

	var old_val = target.get(prop_name)
	var new_val = _deserialize_value(params["value"])

	var undo_redo := get_undo_redo()
	undo_redo.create_action("GoAssist: Set %s.%s" % [node_path, prop_name])
	undo_redo.add_do_property(target, prop_name, new_val)
	undo_redo.add_undo_property(target, prop_name, old_val)
	undo_redo.commit_action()

	return {
		"result": {
			"updated": true,
			"node_path": str(scene_root.get_path_to(target)) if target != scene_root else ".",
			"property_name": prop_name,
			"value": _serialize_value(target.get(prop_name)),
		}
	}


func _validate_res_path(path: String) -> String:
	if path.is_empty():
		return "Path cannot be empty."
	if not path.begins_with("res://"):
		return "Security error: path must stay inside res://."
	if path.contains("..") or path.contains("\\") or path.to_utf8_buffer().has(0):
		return "Security error: path traversal or invalid separator detected."
	return ""


func _cmd_attach_script(params: Dictionary) -> Dictionary:
	var scene_root := get_editor_interface().get_edited_scene_root()
	if scene_root == null:
		return {"error": {"code": -32001, "message": "No edited scene is currently open in Godot."}}

	var node_path := str(params.get("node_path", ""))
	var script_path := str(params.get("script_path", ""))
	var script_content := str(params.get("script_content", ""))

	var path_err := _validate_res_path(script_path)
	if not path_err.is_empty():
		return {"error": {"code": -32003, "message": path_err}}
	if not script_path.ends_with(".gd"):
		return {"error": {"code": -32602, "message": "script_path must end with .gd"}}
	if script_content.strip_edges().is_empty():
		return {"error": {"code": -32602, "message": "script_content cannot be empty."}}

	var target := _resolve_node(scene_root, node_path)
	if target == null:
		return {"error": {"code": -32002, "message": "Target node not found: %s" % node_path}}

	var base_dir := script_path.get_base_dir()
	var dir_err := DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(base_dir))
	if dir_err != OK and dir_err != ERR_ALREADY_EXISTS:
		return {"error": {"code": -32004, "message": "Failed to create script directory %s (err=%d)" % [base_dir, dir_err]}}

	var file := FileAccess.open(script_path, FileAccess.WRITE)
	if file == null:
		return {"error": {"code": -32004, "message": "Failed to write script file %s (err=%d)" % [script_path, FileAccess.get_open_error()]}}
	file.store_string(script_content)
	file.close()

	get_editor_interface().get_resource_filesystem().scan()
	var script_res := ResourceLoader.load(script_path, "Script", ResourceLoader.CACHE_MODE_REPLACE)
	if script_res == null:
		return {"error": {"code": -32005, "message": "Failed to load saved script resource at %s" % script_path}}

	var prev_script = target.get_script()
	var undo_redo := get_undo_redo()
	undo_redo.create_action("GoAssist: Attach script %s" % script_path)
	undo_redo.add_do_method(target, "set_script", script_res)
	undo_redo.add_undo_method(target, "set_script", prev_script)
	undo_redo.commit_action()

	return {
		"result": {
			"attached": true,
			"node_path": str(scene_root.get_path_to(target)) if target != scene_root else ".",
			"script_path": script_path,
			"bytes_written": script_content.to_utf8_buffer().size(),
		}
	}


func _cmd_connect_signal(params: Dictionary) -> Dictionary:
	var scene_root := get_editor_interface().get_edited_scene_root()
	if scene_root == null:
		return {"error": {"code": -32001, "message": "No edited scene is currently open in Godot."}}

	var source_path := str(params.get("source_path", ""))
	var signal_name := str(params.get("signal_name", ""))
	var target_path := str(params.get("target_path", ""))
	var method_name := str(params.get("method_name", ""))

	if source_path.is_empty() or signal_name.is_empty() or target_path.is_empty() or method_name.is_empty():
		return {"error": {"code": -32602, "message": "source_path, signal_name, target_path, and method_name are required."}}

	var source_node := _resolve_node(scene_root, source_path)
	if source_node == null:
		return {"error": {"code": -32002, "message": "Source node not found: %s" % source_path}}

	var target_node := _resolve_node(scene_root, target_path)
	if target_node == null:
		return {"error": {"code": -32002, "message": "Target node not found: %s" % target_path}}

	if not source_node.has_signal(signal_name):
		return {"error": {"code": -32602, "message": "Signal '%s' not found on %s (%s)." % [signal_name, source_path, source_node.get_class()]}}

	var callable := Callable(target_node, method_name)
	var undo_redo := get_undo_redo()
	undo_redo.create_action("GoAssist: Connect %s -> %s.%s" % [signal_name, target_path, method_name])
	if not source_node.is_connected(signal_name, callable):
		undo_redo.add_do_method(source_node, "connect", signal_name, callable, Object.CONNECT_PERSIST)
		undo_redo.add_undo_method(source_node, "disconnect", signal_name, callable)
	undo_redo.commit_action()

	return {
		"result": {
			"connected": true,
			"source_path": source_path,
			"signal_name": signal_name,
			"target_path": target_path,
			"method_name": method_name,
			"flags": "CONNECT_PERSIST",
		}
	}


func _cmd_list_project_files(params: Dictionary) -> Dictionary:
	var extensions: Array = params.get("extensions", [".tscn", ".gd"])
	var files: Array[String] = []
	_scan_dir("res://", extensions, files)
	files.sort()
	return {"result": {"files": files, "count": files.size()}}


func _scan_dir(dir_path: String, extensions: Array, out_files: Array[String]) -> void:
	var dir := DirAccess.open(dir_path)
	if dir == null:
		return
	dir.list_dir_begin()
	var item := dir.get_next()
	while not item.is_empty():
		if item == "." or item == ".." or item == ".godot" or item == "addons" or item == ".git":
			item = dir.get_next()
			continue
		var full_path := dir_path.path_join(item)
		if dir.current_is_dir():
			_scan_dir(full_path, extensions, out_files)
		else:
			for ext in extensions:
				if item.ends_with(str(ext)):
					out_files.append(full_path)
					break
		item = dir.get_next()
	dir.list_dir_end()


func _serialize_value(val) -> Variant:
	match typeof(val):
		TYPE_VECTOR2:
			return {"type": "Vector2", "x": val.x, "y": val.y}
		TYPE_VECTOR2I:
			return {"type": "Vector2i", "x": val.x, "y": val.y}
		TYPE_VECTOR3:
			return {"type": "Vector3", "x": val.x, "y": val.y, "z": val.z}
		TYPE_COLOR:
			return {"type": "Color", "r": val.r, "g": val.g, "b": val.b, "a": val.a}
		TYPE_OBJECT:
			return str(val)
		_:
			return val


func _deserialize_value(val) -> Variant:
	if typeof(val) == TYPE_STRING:
		var s := str(val)
		if s.begins_with("res://") and _validate_res_path(s).is_empty() and ResourceLoader.exists(s):
			return ResourceLoader.load(s)
		return s
	if typeof(val) == TYPE_DICTIONARY:
		var t := str(val.get("type", ""))
		if t == "Vector2" or (t.is_empty() and val.has("x") and val.has("y") and not val.has("z")):
			return Vector2(float(val.get("x", 0.0)), float(val.get("y", 0.0)))
		if t == "Vector2i":
			return Vector2i(int(val.get("x", 0)), int(val.get("y", 0)))
		if t == "Vector3" or (t.is_empty() and val.has("x") and val.has("y") and val.has("z")):
			return Vector3(float(val.get("x", 0.0)), float(val.get("y", 0.0)), float(val.get("z", 0.0)))
		if t == "Color" or (t.is_empty() and val.has("r") and val.has("g") and val.has("b")):
			return Color(float(val.get("r", 1.0)), float(val.get("g", 1.0)), float(val.get("b", 1.0)), float(val.get("a", 1.0)))
		if t == "RectangleShape2D":
			var rect := RectangleShape2D.new()
			if val.has("size") and typeof(val["size"]) == TYPE_DICTIONARY:
				rect.size = Vector2(float(val["size"].get("x", 32.0)), float(val["size"].get("y", 32.0)))
			return rect
		if t == "CircleShape2D":
			var circle := CircleShape2D.new()
			circle.radius = float(val.get("radius", 16.0))
			return circle
		if t == "CapsuleShape2D":
			var cap := CapsuleShape2D.new()
			cap.radius = float(val.get("radius", 16.0))
			cap.height = float(val.get("height", 32.0))
			return cap
	return val
