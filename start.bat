@echo off
echo 正在启动同态加密联邦学习系统...

echo 启动服务器...
start "Server" cmd /k "python server.py"

echo 等待服务器启动...
timeout /t 3

echo 启动客户端...
start "Client 001" cmd /k "python client.py 001"
start "Client 002" cmd /k "python client.py 002"
start "Client 003" cmd /k "python client.py 003"
start "Client 004" cmd /k "python client.py 004"
start "Client 005" cmd /k "python client.py 005"

echo 所有服务已启动完成！
pause
