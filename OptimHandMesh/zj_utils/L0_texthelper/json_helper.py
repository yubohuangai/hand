from compact_json import Formatter, EolStyle


def format_and_save_json(dict_data, file_path, num_inline=3):
    formatter = Formatter()
    formatter.indent_spaces = 4
    formatter.max_inline_complexity = num_inline  
    formatter.json_eol_style = EolStyle.LF 
    formatted_json = formatter.serialize(dict_data)

    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(formatted_json)