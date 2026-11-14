"""Encode labeled real-time and 4x slow diagnostic comparison clips."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', type=Path, required=True)
    args = parser.parse_args()
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is unavailable')
    data = json.loads((args.case / 'metadata.json').read_text())
    title = data.get('title', 'PURE OUTPUT - 4-FRAME LOOKAHEAD PILOT - REAL TIME')
    footer = data.get('footer', 'No smoothing or speed cap. Unmodelled root and legs held fixed.')
    limitation = data.get('limitation', 'Training budgets differ - this is a diagnostic view, not an equal-cost ranking.')
    # Metadata text goes through ffmpeg's drawtext parser, not just argv quoting.
    def escape_text(value):
        return value.replace('\\', '\\\\').replace("'", "").replace(':', '\\:').replace('%', '\\%')
    title, footer, limitation = map(escape_text, (title, footer, limitation))
    font = "fontfile='C\\:/Windows/Fonts/arialbd.ttf'"
    filters = ["drawbox=x=0:y=0:w=iw:h=104:color=black@0.8:t=fill",
               f"drawtext={font}:text='{title}':fontcolor=white:fontsize=25:x=(w-text_w)/2:y=14"]
    positions=data.get('label_positions', (.16, .375, .585, .81))
    if len(positions)<len(data['labels']):raise ValueError('Missing visual label positions')
    for label, x, color in zip(data['labels'], positions, ('0xFF9933', '0x3299FF', '0xBD68EE', '0x38DD8F')):
        filters.append(f"drawtext={font}:text='{label}':fontcolor={color}:fontsize=25:x=w*{x}-text_w/2:y=60")
    filters += ["drawbox=x=0:y=820:w=iw:h=80:color=black@0.8:t=fill",
                f"drawtext={font}:text='{footer}':fontcolor=white:fontsize=21:x=(w-text_w)/2:y=834",
                f"drawtext={font}:text='{limitation}':fontcolor=white:fontsize=20:x=(w-text_w)/2:y=865"]
    output = args.case / 'comparison_fullspeed.mp4'
    subprocess.run([ffmpeg, '-y', '-hide_banner', '-loglevel', 'error', '-filter_threads', '1', '-framerate', '15',
                    '-start_number', '1', '-i', str(args.case / 'frames/frame_%04d.png'),
                    '-i', str(args.case / 'audio.wav'), '-vf', ','.join(filters), '-r', '30',
                    '-c:v', 'libx264', '-crf', '19', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
                    '-shortest', str(output)], check=True)
    # Preserve the same source frame sequence. Slow video deliberately has no
    # stretched/repeated speech, and carries an explicit playback-rate label.
    subprocess.run([ffmpeg, '-y', '-hide_banner', '-loglevel', 'error', '-filter_threads', '1', '-ss', '7', '-t', '3.5',
                    '-i', str(output), '-vf',
                    f"setpts=4*(PTS-STARTPTS),drawbox=x=0:y=0:w=iw:h=48:color=black:t=fill,drawtext={font}:text='4X SLOW - SOURCE 7.0 TO 10.5 SECONDS - NO AUDIO':fontcolor=white:fontsize=25:x=(w-text_w)/2:y=12",
                    '-an', '-r', '30', '-c:v', 'libx264', '-crf', '19',
                    str(args.case / 'comparison_slow4x.mp4')], check=True)
    print(output)


if __name__ == '__main__':
    main()
