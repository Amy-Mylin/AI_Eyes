"""在盒子桌面显示本机控制页；关闭窗口即断开本轮控制连接。"""
import gi
gi.require_version('Gtk', '3.0')
gi.require_version('WebKit2', '4.1')
from gi.repository import Gtk, WebKit2

win = Gtk.Window(title='小鹿 · 盒端联网对话')
win.set_default_size(1060, 700)
view = WebKit2.WebView()
win.add(view)
win.connect('destroy', Gtk.main_quit)
view.load_uri('http://127.0.0.1:18779/')
win.show_all()
Gtk.main()
