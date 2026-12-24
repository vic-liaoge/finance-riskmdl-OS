#!/bin/zsh
cd -- "$(dirname "$0")" || exit 1
/bin/zsh ./启动工作台.command --sync-defaults
rc=$?
read -r "?按回车关闭。"
exit "$rc"
