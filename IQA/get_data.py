import requests

url = "http://ece.iisc.ac.in/~rajivs/courses/aip2016/hvs.rar"
response = requests.get(url)

with open("hvs.rar", "wb") as f:
    f.write(response.content)

print("Download complete!")