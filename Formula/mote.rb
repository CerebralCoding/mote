class Mote < Formula
  desc "Small Zig + Metal inference engine and coding agent for Qwen4-35B-A3B"
  homepage "https://github.com/ddalcu/mote"
  # Version and checksum are set by .github/workflows/release.yml on each release.
  version "0.1.1"
  url "https://github.com/ddalcu/mote/releases/download/v#{version}/mote-macos-arm64.tar.gz"
  sha256 "f696afffcc9f2efbf2b898e1cfcf45af15a9afc89069bfab510bc96446852616"
  license "MIT"

  depends_on arch: :arm64
  depends_on macos: :tahoe

  def install
    # mote reads its Metal kernels from beside the binary, through the symlink.
    libexec.install "mote", "kernels"
    bin.install_symlink libexec/"mote"
    doc.install "LICENSE", "NOTICE"
  end

  test do
    assert_match "usage: mote", shell_output("#{bin}/mote --help")
  end
end
