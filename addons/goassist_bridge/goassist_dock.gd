@tool
extends VBoxContainer

signal test_connection_requested

var _status_label: Label
var _port_label: Label
var _log_view: RichTextLabel
var _test_button: Button
var _clear_button: Button
var _log_entries: Array[String] = []
const MAX_LOG_ENTRIES := 60


func _ready() -> void:
	name = "GoAssist"
	custom_minimum_size = Vector2(240, 260)

	var header := Label.new()
	header.text = "GoAssist MCP Bridge"
	header.add_theme_font_size_override("font_size", 15)
	add_child(header)

	_status_label = Label.new()
	_status_label.text = "Status: Listening"
	add_child(_status_label)

	_port_label = Label.new()
	_port_label.text = "Endpoint: 127.0.0.1:6543"
	add_child(_port_label)

	var button_row := HBoxContainer.new()
	add_child(button_row)

	_test_button = Button.new()
	_test_button.text = "Test Bridge"
	_test_button.pressed.connect(_on_test_pressed)
	button_row.add_child(_test_button)

	_clear_button = Button.new()
	_clear_button.text = "Clear Log"
	_clear_button.pressed.connect(_on_clear_pressed)
	button_row.add_child(_clear_button)

	var log_title := Label.new()
	log_title.text = "Recent MCP Tool Calls:"
	add_child(log_title)

	_log_view = RichTextLabel.new()
	_log_view.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_log_view.scroll_following = true
	_log_view.selection_enabled = true
	add_child(_log_view)


func set_bridge_status(status_text: String, port: int, is_connected: bool) -> void:
	if _status_label:
		_status_label.text = "Status: %s" % status_text
		_status_label.modulate = Color(0.4, 0.95, 0.55) if is_connected else Color(0.95, 0.8, 0.35)
	if _port_label:
		_port_label.text = "Endpoint: 127.0.0.1:%d" % port


func append_log(method_name: String, detail: String, ok: bool = true) -> void:
	var timestamp := Time.get_time_string_from_system()
	var prefix := "[OK]" if ok else "[ERR]"
	var entry := "%s %s %s — %s" % [timestamp, prefix, method_name, detail]
	_log_entries.append(entry)
	if _log_entries.size() > MAX_LOG_ENTRIES:
		_log_entries.remove_at(0)
	if _log_view:
		_log_view.text = "\n".join(_log_entries)


func _on_test_pressed() -> void:
	test_connection_requested.emit()


func _on_clear_pressed() -> void:
	_log_entries.clear()
	if _log_view:
		_log_view.text = ""
