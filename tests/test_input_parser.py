"""输入解析测试：脏 JSON、同义词归一、失败可识别。"""

from agents.order.input_parser import InputParser


def _parser() -> InputParser:
    # parse_data 是纯函数，不需要真实模型
    return InputParser(llm=None)


def test_plain_json():
    parser = _parser()
    data = parser.parse_data(
        '{"intent":"order","mode":"烽火地带","rounds":3,"start_time":"2026-11-20 21:00"}'
    )
    assert data["_parse_failed"] is False
    assert data["intent"] == "order"
    assert data["mode"] == "烽火地带"
    assert data["rounds"] == 3
    assert data["start_time"] is not None


def test_markdown_fenced_json():
    parser = _parser()
    raw = '```json\n{"intent":"order","mode":"全面战场"}\n```'
    data = parser.parse_data(raw)
    assert data["_parse_failed"] is False
    assert data["mode"] == "全面战场"


def test_json_with_leading_prose():
    parser = _parser()
    raw = '好的，解析如下：{"intent":"query","mode":"烽火地带"} 以上。'
    data = parser.parse_data(raw)
    assert data["_parse_failed"] is False
    # 模型偶尔会输出分类器那套词，统一收敛成 consult
    assert data["intent"] == "consult"


def test_trailing_comma_tolerated():
    parser = _parser()
    data = parser.parse_data('{"intent":"order","mode":"烽火地带",}')
    assert data["_parse_failed"] is False
    assert data["mode"] == "烽火地带"


def test_unparseable_marks_failure():
    parser = _parser()
    data = parser.parse_data("抱歉我不知道你在说什么")
    assert data["_parse_failed"] is True


def test_mode_alias_normalization():
    parser = _parser()
    assert parser.parse_data('{"mode":"烽火"}')["mode"] == "烽火地带"
    assert parser.parse_data('{"mode":"大战场"}')["mode"] == "全面战场"
    assert parser.parse_data('{"mode":"排位"}')["mode"] == "全面战场"


def test_package_alias_normalization():
    parser = _parser()
    assert parser.parse_data('{"package":"新客"}')["package"] == "新客特惠累计单"
    assert parser.parse_data('{"package":"单局"}')["package"] == "单局赌约单"
    assert parser.parse_data('{"package":"监狱"}')["package"] == "监狱单"
    assert parser.parse_data('{"package":"冲段"}')["package"] == "排位冲段"


def test_chinese_number_rounds():
    parser = _parser()
    assert parser.parse_data('{"rounds":"三局"}')["rounds"] == 3
    assert parser.parse_data('{"rounds":5}')["rounds"] == 5


def test_unknown_fields_become_none():
    parser = _parser()
    data = parser.parse_data('{"mode":"未知","escort_name":"未知","map_name":null}')
    assert data["mode"] is None
    assert data["escort_name"] is None
    assert data["map_name"] is None


def test_confirmation_normalization():
    parser = _parser()
    assert parser.parse_data('{"confirmation":"好的"}')["confirmation"] == "yes"
    assert parser.parse_data('{"confirmation":"不要"}')["confirmation"] == "no"
    assert parser.parse_data('{"confirmation":"未知"}')["confirmation"] == "未知"


def test_bad_time_kept_as_none():
    parser = _parser()
    data = parser.parse_data('{"start_time":"今晚"}')
    assert data["start_time"] is None
    assert data["start_time_raw"] == "今晚"


def test_gender_normalization():
    parser = _parser()
    assert parser.parse_data('{"gender":"女"}')["gender"] == "女"
    assert parser.parse_data('{"gender":"女生"}')["gender"] == "女"
    assert parser.parse_data('{"gender":"male"}')["gender"] == "男"
    assert parser.parse_data('{"gender":"未知"}')["gender"] is None


def test_escort_count_normalization():
    parser = _parser()
    assert parser.parse_data('{"escort_count":"双护"}')["escort_count"] == 2
    assert parser.parse_data('{"escort_count":"单护"}')["escort_count"] == 1
    assert parser.parse_data('{"escort_count":2}')["escort_count"] == 2
    assert parser.parse_data('{"escort_count":"带两个"}')["escort_count"] == 2
    assert parser.parse_data('{"escort_count":"未知"}')["escort_count"] is None
