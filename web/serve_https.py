import http.server
import ssl
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

httpd = http.server.HTTPServer(('0.0.0.0', 8443), http.server.SimpleHTTPRequestHandler)

ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(certfile='certs/cert.pem', keyfile='certs/key.pem')
httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)

print('HTTPS server on https://0.0.0.0:8443')
httpd.serve_forever()
