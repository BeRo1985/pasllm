(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Image.JPEG;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     PasLLM.Types;

// Sizes of the tables of the JPEG encoder
const PasLLMJPEGBlockSize=64;
      PasLLMJPEGComponentCount=3;
      PasLLMJPEGQuantizationTableCount=2;
      PasLLMJPEGHuffmanTableCount=4;
      PasLLMJPEGHuffmanSymbolCount=256;
      PasLLMJPEGHuffmanCodeLengthCount=16;
      PasLLMJPEGMaximumHuffmanSymbols=257;
      PasLLMJPEGMaximumHuffmanCodeSize=32;
      PasLLMJPEGDCCodeCount=12;
      PasLLMJPEGACCodeCount=256;

type // A symbol of a Huffman table with its frequency, or with its code length once the lengths are computed
     TPasLLMJPEGHuffmanSymbolFrequency=record
      Key:TPasLLMUInt32;
      Index:TPasLLMUInt32;
     end;
     PPasLLMJPEGHuffmanSymbolFrequency=^TPasLLMJPEGHuffmanSymbolFrequency;

     // The used symbols of one Huffman table together with the reserved symbol
     TPasLLMJPEGHuffmanSymbolFrequencies=array[0..PasLLMJPEGMaximumHuffmanSymbols] of TPasLLMJPEGHuffmanSymbolFrequency;
     PPasLLMJPEGHuffmanSymbolFrequencies=^TPasLLMJPEGHuffmanSymbolFrequencies;

     // Number of Huffman codes per code length while the code lengths are limited
     TPasLLMJPEGHuffmanCodeSizeCounts=array[0..PasLLMJPEGMaximumHuffmanCodeSize] of TPasLLMInt32;

     // Samples, transformed values and quantized coefficients of one 8x8 block
     TPasLLMJPEGBlockBytes=array[0..PasLLMJPEGBlockSize-1] of TPasLLMUInt8;
     TPasLLMJPEGBlockWords=array[0..PasLLMJPEGBlockSize-1] of TPasLLMInt16;
     PPasLLMJPEGBlockWords=^TPasLLMJPEGBlockWords;
     TPasLLMJPEGBlockIntegers=array[0..PasLLMJPEGBlockSize-1] of TPasLLMInt32;
     PPasLLMJPEGBlockIntegers=^TPasLLMJPEGBlockIntegers;

     // Tables of the encoder: quantization tables in zigzag order, and Huffman tables in the order DC luminance,
     // DC chrominance, AC luminance, AC chrominance
     TPasLLMJPEGQuantizationTables=array[0..PasLLMJPEGQuantizationTableCount-1] of TPasLLMJPEGBlockIntegers;
     TPasLLMJPEGHuffmanCodes=array[0..PasLLMJPEGHuffmanTableCount-1,0..PasLLMJPEGHuffmanSymbolCount-1] of TPasLLMUInt32;
     TPasLLMJPEGHuffmanCodeSizes=array[0..PasLLMJPEGHuffmanTableCount-1,0..PasLLMJPEGHuffmanSymbolCount-1] of TPasLLMUInt8;
     TPasLLMJPEGHuffmanBits=array[0..PasLLMJPEGHuffmanTableCount-1,0..PasLLMJPEGHuffmanCodeLengthCount] of TPasLLMUInt8;
     TPasLLMJPEGHuffmanValues=array[0..PasLLMJPEGHuffmanTableCount-1,0..PasLLMJPEGHuffmanSymbolCount-1] of TPasLLMUInt8;
     TPasLLMJPEGHuffmanCounts=array[0..PasLLMJPEGHuffmanTableCount-1,0..PasLLMJPEGHuffmanSymbolCount-1] of TPasLLMUInt32;
     TPasLLMJPEGComponentSamplings=array[0..PasLLMJPEGComponentCount-1] of TPasLLMUInt8;
     TPasLLMJPEGLastDCValues=array[0..PasLLMJPEGComponentCount-1] of TPasLLMInt32;

     { TPasLLMJPEGEncoder }

     // Baseline JFIF encoder for RGBA8 pixels. It writes greyscale, 4:4:4, 4:2:2 or 4:2:0 and, in the default
     // two-pass mode, Huffman tables optimized for the image. In the libjpeg-compatible mode the color conversion,
     // the chroma downsampling, the forward DCT and the quantization compute the same coefficients as libjpeg with
     // its standard quantization tables, so the decoded pixels equal those of a libjpeg encode at the same quality.
     TPasLLMJPEGEncoder=class
      private
       fQuality:TPasLLMInt32;
       fTwoPass:boolean;
       fNoChromaDiscrimination:boolean;
       fLibJPEGCompatible:boolean;
       fCountComponents:TPasLLMInt32;
       fComponentHorizontalSamples:TPasLLMJPEGComponentSamplings;
       fComponentVerticalSamples:TPasLLMJPEGComponentSamplings;
       fImageWidth:TPasLLMInt32;
       fImageHeight:TPasLLMInt32;
       fImageWidthMCU:TPasLLMInt32;
       fImageHeightMCU:TPasLLMInt32;
       fMCUsPerRow:TPasLLMInt32;
       fMCUWidth:TPasLLMInt32;
       fMCUHeight:TPasLLMInt32;
       fMCUChannels:TPasLLMUInt8DynamicArray;
       fMCUChannelSize:TPasLLMSizeInt;
       fMCUYOffset:TPasLLMInt32;
       fChromaValidRows:TPasLLMInt32;
       fSamples8Bit:TPasLLMJPEGBlockBytes;
       fSamples16Bit:TPasLLMJPEGBlockWords;
       fSamples32Bit:TPasLLMJPEGBlockIntegers;
       fCoefficients:TPasLLMJPEGBlockWords;
       fQuantizationTables:TPasLLMJPEGQuantizationTables;
       fHuffmanCodes:TPasLLMJPEGHuffmanCodes;
       fHuffmanCodeSizes:TPasLLMJPEGHuffmanCodeSizes;
       fHuffmanBits:TPasLLMJPEGHuffmanBits;
       fHuffmanValues:TPasLLMJPEGHuffmanValues;
       fHuffmanCounts:TPasLLMJPEGHuffmanCounts;
       fLastDCValues:TPasLLMJPEGLastDCValues;
       fBitsBuffer:TPasLLMUInt32;
       fBitsBufferSize:TPasLLMUInt32;
       fPassIndex:TPasLLMInt32;
       fCompressedData:TPasLLMUInt8DynamicArray;
       fCompressedDataPosition:TPasLLMSizeInt;
       fBlockEncodingMode:TPasLLMInt32;
       procedure EmitByte(const aValue:TPasLLMUInt8);
       procedure EmitWord(const aValue:TPasLLMUInt32);
       procedure EmitMarker(const aMarker:TPasLLMUInt8);
       procedure EmitJFIFApp0;
       procedure EmitDQT;
       procedure EmitSOF;
       procedure EmitDHT(const aTableIndex,aIndex:TPasLLMInt32;const aACFlag:boolean);
       procedure EmitDHTs;
       procedure EmitSOS;
       procedure EmitMarkers;
       procedure ConvertRGBAToY(const aDestinationY,aSource:PPasLLMUInt8Array;const aCount:TPasLLMInt32);
       procedure ConvertRGBAToYCbCr(const aDestinationY,aDestinationCb,aDestinationCr,aSource:PPasLLMUInt8Array;const aCount:TPasLLMInt32);
       procedure ComputeHuffmanTable(const aTableIndex:TPasLLMInt32);
       function InitFirstPass:boolean;
       function InitSecondPass:boolean;
       procedure ComputeQuantizationTable(const aTableIndex:TPasLLMInt32;const aSource:array of TPasLLMInt16);
       function Setup(const aWidth,aHeight:TPasLLMInt32):boolean;
       procedure PutBits(const aBits,aLength:TPasLLMUInt32);
       procedure LoadBlock8x8(const aBlockX,aBlockY,aComponent:TPasLLMInt32);
       procedure LoadBlock16x8(const aBlockX,aComponent:TPasLLMInt32);
       procedure LoadBlock16x8x8(const aBlockX,aComponent:TPasLLMInt32);
       procedure LoadBlock16x8LibJPEG(const aBlockX,aComponent:TPasLLMInt32);
       procedure LoadBlock16x8x8LibJPEG(const aBlockX,aComponent:TPasLLMInt32);
       procedure DCT2D;
       procedure ForwardDCTLibJPEG;
       procedure LoadQuantizedCoefficients(const aComponentIndex:TPasLLMInt32);
       procedure CodeCoefficientsPassOne(const aComponentIndex:TPasLLMInt32);
       procedure CodeCoefficientsPassTwo(const aComponentIndex:TPasLLMInt32);
       procedure CodeBlock(const aComponentIndex:TPasLLMInt32);
       procedure ProcessMCURow;
       procedure LoadMCU(const aScanline:TPasLLMPointer);
       function RadixSortSymbols(const aCountSymbols:TPasLLMUInt32;const aSymbolsA,aSymbolsB:PPasLLMJPEGHuffmanSymbolFrequencies):PPasLLMJPEGHuffmanSymbolFrequencies;
       procedure CalculateMinimumRedundancy(const aSymbols:PPasLLMJPEGHuffmanSymbolFrequencies;const aCount:TPasLLMInt32);
       procedure HuffmanEnforceMaxCodeSize(var aCountCodes:TPasLLMJPEGHuffmanCodeSizeCounts;const aCodeListLength,aMaxCodeSize:TPasLLMInt32);
       procedure OptimizeHuffmanTable(const aTableIndex,aTableLength:TPasLLMInt32);
       function TerminatePassOne:boolean;
       function TerminatePassTwo:boolean;
       function ProcessEndOfImage:boolean;
       function ProcessScanline(const aScanline:TPasLLMPointer):boolean;
      public
       constructor Create;
       destructor Destroy; override;
       function Encode(const aFrameData:TPasLLMPointer;const aWidth,aHeight,aQuality:TPasLLMInt32;out aCompressedData:TPasLLMUInt8DynamicArray;const aFast:boolean=false;const aChromaSubsampling:TPasLLMInt32=-1):boolean;
       property LibJPEGCompatible:boolean read fLibJPEGCompatible write fLibJPEGCompatible;
     end;

// Decodes a JPEG stream into straight-alpha RGBA8 pixels (alpha 255) in top-to-bottom row order. With
// aHeaderOnly only the dimensions are read. External decoders are used where available unless
// aUseExternalLibraries is false. Returns false for invalid or unsupported data.
function PasLLMLoadJPEGImage(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;out aImageWidth,aImageHeight:TPasLLMInt32;const aHeaderOnly:boolean;const aUseExternalLibraries:boolean=true):boolean;

// Encodes RGBA8 pixels (alpha is ignored) as a baseline JFIF stream. aChromaSubsampling selects 4:4:4 (0),
// 4:2:2 (1) or 4:2:0 (2); -1 chooses by quality, or 4:2:0 in the libjpeg-compatible mode.
function PasLLMSaveJPEGImage(const aImageData:TPasLLMPointer;const aImageWidth,aImageHeight:TPasLLMInt32;out aDestData:TPasLLMUInt8DynamicArray;const aQuality:TPasLLMInt32=99;const aFast:boolean=false;const aChromaSubsampling:TPasLLMInt32=-1;const aLibJPEGCompatible:boolean=false):boolean;

implementation

{$ifndef PasLLMPureImageCodecs}
{$if defined(fpc)}
uses dynlibs,
     FPImage,
     FPReadJPEG;
{$elseif defined(Windows)}
uses Windows;
{$ifend}
{$endif}

// Order of the coefficients of a block in the entropy-coded data: the natural position of the k-th zigzag
// coefficient, followed by guard entries for corrupt runs past the end of the block
const PasLLMJPEGNaturalOrder:array[0..79] of TPasLLMUInt8=
       (
        0,1,8,16,9,2,3,10,
        17,24,32,25,18,11,4,5,
        12,19,26,33,40,48,41,34,
        27,20,13,6,7,14,21,28,
        35,42,49,56,57,50,43,36,
        29,22,15,23,30,37,44,51,
        58,59,52,45,38,31,39,46,
        53,60,61,54,47,55,62,63,
        63,63,63,63,63,63,63,63,
        63,63,63,63,63,63,63,63
       );

      // Standard luminance and chrominance quantization tables of the JPEG standard (Annex K) in zigzag order
      PasLLMJPEGStandardLuminanceQuantizationTable:array[0..PasLLMJPEGBlockSize-1] of TPasLLMInt16=
       (
        16,11,12,14,12,10,16,14,
        13,14,18,17,16,19,24,40,
        26,24,22,22,24,49,35,37,
        29,40,58,51,61,60,57,51,
        56,55,64,72,92,78,64,68,
        87,69,55,56,80,109,81,87,
        95,98,103,104,103,62,77,113,
        121,112,100,120,92,101,103,99
       );

      PasLLMJPEGStandardChrominanceQuantizationTable:array[0..PasLLMJPEGBlockSize-1] of TPasLLMInt16=
       (
        17,18,18,24,21,24,47,26,
        26,47,99,66,56,66,99,99,
        99,99,99,99,99,99,99,99,
        99,99,99,99,99,99,99,99,
        99,99,99,99,99,99,99,99,
        99,99,99,99,99,99,99,99,
        99,99,99,99,99,99,99,99,
        99,99,99,99,99,99,99,99
       );

      // Standard Huffman tables of the JPEG standard (Annex K): code counts per length 1 to 16 at the indices
      // 1 to 16, and the symbols in code order
      PasLLMJPEGStandardDCLuminanceBits:array[0..PasLLMJPEGHuffmanCodeLengthCount] of TPasLLMUInt8=
       (
        0,0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0
       );

      PasLLMJPEGStandardDCLuminanceValues:array[0..PasLLMJPEGDCCodeCount-1] of TPasLLMUInt8=
       (
        0,1,2,3,4,5,6,7,8,9,10,11
       );

      PasLLMJPEGStandardACLuminanceBits:array[0..PasLLMJPEGHuffmanCodeLengthCount] of TPasLLMUInt8=
       (
        0,0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,$7d
       );

      PasLLMJPEGStandardACLuminanceValues:array[0..161] of TPasLLMUInt8=
       (
        $01,$02,$03,$00,$04,$11,$05,$12,$21,$31,$41,$06,$13,$51,$61,$07,
        $22,$71,$14,$32,$81,$91,$a1,$08,$23,$42,$b1,$c1,$15,$52,$d1,$f0,
        $24,$33,$62,$72,$82,$09,$0a,$16,$17,$18,$19,$1a,$25,$26,$27,$28,
        $29,$2a,$34,$35,$36,$37,$38,$39,$3a,$43,$44,$45,$46,$47,$48,$49,
        $4a,$53,$54,$55,$56,$57,$58,$59,$5a,$63,$64,$65,$66,$67,$68,$69,
        $6a,$73,$74,$75,$76,$77,$78,$79,$7a,$83,$84,$85,$86,$87,$88,$89,
        $8a,$92,$93,$94,$95,$96,$97,$98,$99,$9a,$a2,$a3,$a4,$a5,$a6,$a7,
        $a8,$a9,$aa,$b2,$b3,$b4,$b5,$b6,$b7,$b8,$b9,$ba,$c2,$c3,$c4,$c5,
        $c6,$c7,$c8,$c9,$ca,$d2,$d3,$d4,$d5,$d6,$d7,$d8,$d9,$da,$e1,$e2,
        $e3,$e4,$e5,$e6,$e7,$e8,$e9,$ea,$f1,$f2,$f3,$f4,$f5,$f6,$f7,$f8,
        $f9,$fa
       );

      PasLLMJPEGStandardDCChrominanceBits:array[0..PasLLMJPEGHuffmanCodeLengthCount] of TPasLLMUInt8=
       (
        0,0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0
       );

      PasLLMJPEGStandardDCChrominanceValues:array[0..PasLLMJPEGDCCodeCount-1] of TPasLLMUInt8=
       (
        0,1,2,3,4,5,6,7,8,9,10,11
       );

      PasLLMJPEGStandardACChrominanceBits:array[0..PasLLMJPEGHuffmanCodeLengthCount] of TPasLLMUInt8=
       (
        0,0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,$77
       );

      PasLLMJPEGStandardACChrominanceValues:array[0..161] of TPasLLMUInt8=
       (
        $00,$01,$02,$03,$11,$04,$05,$21,$31,$06,$12,$41,$51,$07,$61,$71,
        $13,$22,$32,$81,$08,$14,$42,$91,$a1,$b1,$c1,$09,$23,$33,$52,$f0,
        $15,$62,$72,$d1,$0a,$16,$24,$34,$e1,$25,$f1,$17,$18,$19,$1a,$26,
        $27,$28,$29,$2a,$35,$36,$37,$38,$39,$3a,$43,$44,$45,$46,$47,$48,
        $49,$4a,$53,$54,$55,$56,$57,$58,$59,$5a,$63,$64,$65,$66,$67,$68,
        $69,$6a,$73,$74,$75,$76,$77,$78,$79,$7a,$82,$83,$84,$85,$86,$87,
        $88,$89,$8a,$92,$93,$94,$95,$96,$97,$98,$99,$9a,$a2,$a3,$a4,$a5,
        $a6,$a7,$a8,$a9,$aa,$b2,$b3,$b4,$b5,$b6,$b7,$b8,$b9,$ba,$c2,$c3,
        $c4,$c5,$c6,$c7,$c8,$c9,$ca,$d2,$d3,$d4,$d5,$d6,$d7,$d8,$d9,$da,
        $e2,$e3,$e4,$e5,$e6,$e7,$e8,$e9,$ea,$f2,$f3,$f4,$f5,$f6,$f7,$f8,
        $f9,$fa
       );

      // Fixed-point factors of the integer DCT and inverse DCT of libjpeg (13 fractional bits), after Loeffler,
      // Ligtenberg and Moschytz
      PasLLMJPEGConstantBits=13;
      PasLLMJPEGPass1Bits=2;
      PasLLMJPEGFix0298631336=2446;
      PasLLMJPEGFix0390180644=3196;
      PasLLMJPEGFix0541196100=4433;
      PasLLMJPEGFix0765366865=6270;
      PasLLMJPEGFix0899976223=7373;
      PasLLMJPEGFix1175875602=9633;
      PasLLMJPEGFix1501321110=12299;
      PasLLMJPEGFix1847759065=15137;
      PasLLMJPEGFix1961570560=16069;
      PasLLMJPEGFix2053119869=16819;
      PasLLMJPEGFix2562915447=20995;
      PasLLMJPEGFix3072711026=25172;

      // Bit width of the lookahead table of the Huffman decoder
      PasLLMJPEGLookAheadBits=9;
      PasLLMJPEGLookAheadSize=1 shl PasLLMJPEGLookAheadBits;

      // Number of components and tables the decoder keeps
      PasLLMJPEGDecoderComponentCount=3;
      PasLLMJPEGDecoderQuantizationTableCount=4;
      PasLLMJPEGDecoderHuffmanTableCount=8;
      PasLLMJPEGDecoderScanComponentCount=4;

      // Range limit table size of the inverse DCT output
      PasLLMJPEGRangeLimitSize=1024;

type EPasLLMJPEGDecoder=class(Exception);

     // How a decoded component reaches the full image resolution
     TPasLLMJPEGUpsampleMethod=
      (
       FullSize,
       H2V1Fancy,
       H2V1Box,
       H1V2Fancy,
       H2V2Fancy,
       H2V2Box,
       Replicate
      );

     // Quantization table in natural order, as 16-bit multipliers like the integer inverse DCT of libjpeg
     TPasLLMJPEGQuantizationTable=array[0..PasLLMJPEGBlockSize-1] of TPasLLMInt16;
     PPasLLMJPEGQuantizationTable=^TPasLLMJPEGQuantizationTable;

     // Quantized coefficients of all blocks of a component, 64 per block in natural order
     TPasLLMJPEGCoefficients=array of TPasLLMInt16;

     // Huffman decoding table: lookahead for codes up to nine bits, canonical code limits for longer codes
     TPasLLMJPEGHuffmanTable=record
      MaximumCode:array[0..PasLLMJPEGHuffmanCodeLengthCount+1] of TPasLLMInt32;
      ValueOffset:array[0..PasLLMJPEGHuffmanCodeLengthCount] of TPasLLMInt32;
      LookAheadBits:array[0..PasLLMJPEGLookAheadSize-1] of TPasLLMUInt8;
      LookAheadSymbols:array[0..PasLLMJPEGLookAheadSize-1] of TPasLLMUInt8;
      Values:array[0..PasLLMJPEGHuffmanSymbolCount-1] of TPasLLMUInt8;
      MaximumValue:TPasLLMInt32;
      Defined:boolean;
     end;
     PPasLLMJPEGHuffmanTable=^TPasLLMJPEGHuffmanTable;

     // One color component of the frame being decoded
     TPasLLMJPEGDecoderComponent=record
      ID:TPasLLMInt32;
      HorizontalSampling:TPasLLMInt32;
      VerticalSampling:TPasLLMInt32;
      QuantizationTableIndex:TPasLLMInt32;
      QuantizationTable:TPasLLMJPEGQuantizationTable;
      QuantizationLatched:boolean;
      DCTableIndex:TPasLLMInt32;
      ACTableIndex:TPasLLMInt32;
      DCPredictor:TPasLLMInt32;
      Width:TPasLLMInt32;
      Height:TPasLLMInt32;
      WidthInBlocks:TPasLLMInt32;
      HeightInBlocks:TPasLLMInt32;
      BlocksPerLine:TPasLLMInt32;
      BlocksPerColumn:TPasLLMInt32;
      Coefficients:TPasLLMJPEGCoefficients;
      Samples:TPasLLMUInt8DynamicArray;
      SampleStride:TPasLLMSizeInt;
      UpsampleMethod:TPasLLMJPEGUpsampleMethod;
      HorizontalExpansion:TPasLLMInt32;
      VerticalExpansion:TPasLLMInt32;
      RowBuffer:TPasLLMUInt8DynamicArray;
     end;
     PPasLLMJPEGDecoderComponent=^TPasLLMJPEGDecoderComponent;

     // Color space of the decoded components
     TPasLLMJPEGColorSpace=
      (
       Greyscale,
       YCbCr,
       RGB
      );

     { TPasLLMJPEGDecoder }

     // Baseline, extended sequential and progressive Huffman-coded JPEG decoder for one or three components. It
     // keeps the coefficients of all blocks and computes the pixels like libjpeg: integer inverse DCT, triangle
     // filter ("fancy") upsampling of the chroma and fixed-point YCbCr to RGB conversion.
     TPasLLMJPEGDecoder=class
      private
       fData:PPasLLMUInt8Array;
       fDataSize:TPasLLMSizeInt;
       fPosition:TPasLLMSizeInt;
       fBitBuffer:TPasLLMUInt32;
       fBitCount:TPasLLMInt32;
       fPaddingBits:TPasLLMInt32;
       fUnreadMarker:TPasLLMInt32;
       fFrameSeen:boolean;
       fProgressive:boolean;
       fWidth:TPasLLMInt32;
       fHeight:TPasLLMInt32;
       fCountComponents:TPasLLMInt32;
       fComponents:array[0..PasLLMJPEGDecoderComponentCount-1] of TPasLLMJPEGDecoderComponent;
       fMaximumHorizontalSampling:TPasLLMInt32;
       fMaximumVerticalSampling:TPasLLMInt32;
       fMCUsPerLine:TPasLLMInt32;
       fMCUsPerColumn:TPasLLMInt32;
       fQuantizationTables:array[0..PasLLMJPEGDecoderQuantizationTableCount-1] of TPasLLMJPEGQuantizationTable;
       fQuantizationDefined:array[0..PasLLMJPEGDecoderQuantizationTableCount-1] of boolean;
       fHuffmanTables:array[0..PasLLMJPEGDecoderHuffmanTableCount-1] of TPasLLMJPEGHuffmanTable;
       fRestartInterval:TPasLLMInt32;
       fSawJFIF:boolean;
       fSawAdobe:boolean;
       fAdobeTransform:TPasLLMInt32;
       fScanComponents:array[0..PasLLMJPEGDecoderScanComponentCount-1] of TPasLLMInt32;
       fScanCountComponents:TPasLLMInt32;
       fSpectralStart:TPasLLMInt32;
       fSpectralEnd:TPasLLMInt32;
       fApproximationHigh:TPasLLMInt32;
       fApproximationLow:TPasLLMInt32;
       fEndOfBandRun:TPasLLMInt32;
       fScansDecoded:TPasLLMInt32;
       fRangeLimit:array[0..PasLLMJPEGRangeLimitSize-1] of TPasLLMUInt8;
       fCrToRed:array[0..255] of TPasLLMInt32;
       fCbToBlue:array[0..255] of TPasLLMInt32;
       fCrToGreen:array[0..255] of TPasLLMInt32;
       fCbToGreen:array[0..255] of TPasLLMInt32;
       procedure Fail;
       function ReadSegmentLength:TPasLLMInt32;
       function SegmentByte(const aOffset:TPasLLMSizeInt):TPasLLMInt32;
       procedure FillBitBuffer;
       function PeekBits(const aCount:TPasLLMInt32):TPasLLMInt32;
       procedure SkipBits(const aCount:TPasLLMInt32);
       function GetBits(const aCount:TPasLLMInt32):TPasLLMInt32;
       function ReceiveExtend(const aSize:TPasLLMInt32):TPasLLMInt32;
       function DecodeHuffman(const aTable:PPasLLMJPEGHuffmanTable):TPasLLMInt32;
       function FindMarker:TPasLLMInt32;
       function NextMarker:TPasLLMInt32;
       procedure BuildHuffmanTable(const aTable:PPasLLMJPEGHuffmanTable;const aCounts,aValues:array of TPasLLMUInt8);
       procedure ReadFrame(const aProgressive:boolean);
       procedure ReadHuffmanTables;
       procedure ReadQuantizationTables;
       procedure ReadRestartInterval;
       procedure ReadApplication0;
       procedure ReadApplication14;
       procedure SkipSegment;
       procedure EnsureHuffmanTable(const aIndex:TPasLLMInt32;const aDC:boolean);
       procedure ReadScan;
       procedure ProcessRestart;
       procedure DecodeBlock(const aComponent:PPasLLMJPEGDecoderComponent;const aBlockRow,aBlockColumn:TPasLLMInt32);
       procedure DecodeBlockSequential(const aComponent:PPasLLMJPEGDecoderComponent;const aBlock:PPasLLMJPEGBlockWords);
       procedure DecodeBlockDCFirst(const aComponent:PPasLLMJPEGDecoderComponent;const aBlock:PPasLLMJPEGBlockWords);
       procedure DecodeBlockDCRefine(const aBlock:PPasLLMJPEGBlockWords);
       procedure DecodeBlockACFirst(const aComponent:PPasLLMJPEGDecoderComponent;const aBlock:PPasLLMJPEGBlockWords);
       procedure DecodeBlockACRefine(const aComponent:PPasLLMJPEGDecoderComponent;const aBlock:PPasLLMJPEGBlockWords);
       procedure DecodeScan;
       procedure InverseDCT(const aBlock:PPasLLMJPEGBlockWords;const aQuantization:PPasLLMJPEGQuantizationTable;const aOutput:PPasLLMUInt8Array;const aStride:TPasLLMSizeInt);
       procedure TransformComponents;
       function UpsampleRow(const aComponent:PPasLLMJPEGDecoderComponent;const aRow:TPasLLMInt32):PPasLLMUInt8Array;
       function ColorSpace:TPasLLMJPEGColorSpace;
       procedure ConvertToRGBA(const aImageData:PPasLLMUInt8Array);
      public
       constructor Create;
       destructor Destroy; override;
       function Decode(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;out aImageWidth,aImageHeight:TPasLLMInt32;const aHeaderOnly:boolean):boolean;
     end;

{$ifndef PasLLMPureImageCodecs}
     // C unsigned long of the TurboJPEG interface: 32 bits on Windows, the pointer width elsewhere
     TPasLLMTurboJPEGSize={$ifdef Windows}TPasLLMUInt32{$else}TPasLLMPtrUInt{$endif};

     // Entry points of the TurboJPEG library used by the decoder; the library exports them as cdecl on every target
     TPasLLMTurboJPEGInitDecompress=function:TPasLLMPointer; cdecl;

     TPasLLMTurboJPEGDestroy=function(aHandle:TPasLLMPointer):TPasLLMInt32; cdecl;

     TPasLLMTurboJPEGDecompressHeader2=function(aHandle:TPasLLMPointer;
                                                aJPEGBuffer:TPasLLMPointer;
                                                aJPEGSize:TPasLLMTurboJPEGSize;
                                                out aWidth:TPasLLMInt32;
                                                out aHeight:TPasLLMInt32;
                                                out aJPEGSubsampling:TPasLLMInt32):TPasLLMInt32; cdecl;

     TPasLLMTurboJPEGDecompress2=function(aHandle:TPasLLMPointer;
                                          aJPEGBuffer:TPasLLMPointer;
                                          aJPEGSize:TPasLLMTurboJPEGSize;
                                          aDestinationBuffer:TPasLLMPointer;
                                          aWidth:TPasLLMInt32;
                                          aPitch:TPasLLMInt32;
                                          aHeight:TPasLLMInt32;
                                          aPixelFormat:TPasLLMInt32;
                                          aFlags:TPasLLMInt32):TPasLLMInt32; cdecl;

// TurboJPEG pixel format RGBA and the fast inverse DCT flag
const PasLLMTurboJPEGPixelFormatRGBA=7;
      PasLLMTurboJPEGFlagFastDCT=2048;

// The TurboJPEG library, loaded once at initialization and left unchanged afterwards
var TurboJPEGLibrary:{$ifdef fpc}TLibHandle{$else}HMODULE{$endif}=0;
    TurboJPEGInitDecompress:TPasLLMTurboJPEGInitDecompress=nil;
    TurboJPEGDestroy:TPasLLMTurboJPEGDestroy=nil;
    TurboJPEGDecompressHeader2:TPasLLMTurboJPEGDecompressHeader2=nil;
    TurboJPEGDecompress2:TPasLLMTurboJPEGDecompress2=nil;
{$endif}

// Arithmetic shift to the right, rounding towards minus infinity like the RIGHT_SHIFT of libjpeg
function ShiftRight(const aValue,aShift:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 {$ifdef HasSAR}
 result:=SarLongint(aValue,aShift);
 {$else}
 if aValue<0 then begin
  result:=not ((not aValue) shr aShift);
 end else begin
  result:=aValue shr aShift;
 end;
 {$endif}
end;

// Shift to the right with rounding like the DESCALE of libjpeg
function Descale(const aValue,aShift:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 result:=ShiftRight(aValue+(1 shl (aShift-1)),aShift);
end;

// Limits a value to 0..255
function ClampToByte(const aValue:TPasLLMInt32):TPasLLMUInt8; {$ifdef CAN_INLINE}inline;{$endif}
begin
 if aValue<0 then begin
  result:=0;
 end else if aValue>255 then begin
  result:=255;
 end else begin
  result:=aValue;
 end;
end;

{ TPasLLMJPEGEncoder }

constructor TPasLLMJPEGEncoder.Create;
begin
 inherited Create;
 fMCUChannels:=nil;
 fCompressedData:=nil;
 fLibJPEGCompatible:=false;
 fNoChromaDiscrimination:=false;
end;

destructor TPasLLMJPEGEncoder.Destroy;
begin
 fMCUChannels:=nil;
 fCompressedData:=nil;
 inherited Destroy;
end;

// Appends a byte to the compressed data
procedure TPasLLMJPEGEncoder.EmitByte(const aValue:TPasLLMUInt8);
begin
 if length(fCompressedData)<=fCompressedDataPosition then begin
  SetLength(fCompressedData,(fCompressedDataPosition*2)+4096);
 end;
 fCompressedData[fCompressedDataPosition]:=aValue;
 inc(fCompressedDataPosition);
end;

// Appends a big-endian 16-bit value
procedure TPasLLMJPEGEncoder.EmitWord(const aValue:TPasLLMUInt32);
begin
 EmitByte((aValue shr 8) and $ff);
 EmitByte(aValue and $ff);
end;

// Appends a marker code
procedure TPasLLMJPEGEncoder.EmitMarker(const aMarker:TPasLLMUInt8);
begin
 EmitByte($ff);
 EmitByte(aMarker);
end;

// Writes the JFIF APP0 segment: version 1.1, no density unit, aspect ratio 1:1, no thumbnail
procedure TPasLLMJPEGEncoder.EmitJFIFApp0;
const MarkerAPP0=$e0;
begin
 EmitMarker(MarkerAPP0);
 EmitWord(16);
 EmitByte($4a);
 EmitByte($46);
 EmitByte($49);
 EmitByte($46);
 EmitByte(0);
 EmitByte(1);
 EmitByte(1);
 EmitByte(0);
 EmitWord(1);
 EmitWord(1);
 EmitByte(0);
 EmitByte(0);
end;

// Writes the quantization tables, one for luminance and, with color, one for chrominance
procedure TPasLLMJPEGEncoder.EmitDQT;
const MarkerDQT=$db;
var TableIndex,Index,TableCount:TPasLLMInt32;
begin
 if fCountComponents=3 then begin
  TableCount:=2;
 end else begin
  TableCount:=1;
 end;
 for TableIndex:=0 to TableCount-1 do begin
  EmitMarker(MarkerDQT);
  EmitWord(64+3);
  EmitByte(TableIndex);
  for Index:=0 to PasLLMJPEGBlockSize-1 do begin
   EmitByte(fQuantizationTables[TableIndex,Index]);
  end;
 end;
end;

// Writes the baseline frame header with the components and their sampling factors
procedure TPasLLMJPEGEncoder.EmitSOF;
const MarkerSOF0=$c0;
var ComponentIndex:TPasLLMInt32;
begin
 EmitMarker(MarkerSOF0);
 EmitWord((3*fCountComponents)+8);
 EmitByte(8);
 EmitWord(fImageHeight);
 EmitWord(fImageWidth);
 EmitByte(fCountComponents);
 for ComponentIndex:=0 to fCountComponents-1 do begin
  EmitByte(ComponentIndex+1);
  EmitByte((fComponentHorizontalSamples[ComponentIndex] shl 4)+fComponentVerticalSamples[ComponentIndex]);
  if ComponentIndex>0 then begin
   EmitByte(1);
  end else begin
   EmitByte(0);
  end;
 end;
end;

// Writes one Huffman table
procedure TPasLLMJPEGEncoder.EmitDHT(const aTableIndex,aIndex:TPasLLMInt32;const aACFlag:boolean);
const MarkerDHT=$c4;
var Index,Count:TPasLLMInt32;
begin

 // Count the codes of the table
 EmitMarker(MarkerDHT);
 Count:=0;
 for Index:=1 to PasLLMJPEGHuffmanCodeLengthCount do begin
  inc(Count,fHuffmanBits[aTableIndex,Index]);
 end;

 // Header, code counts per length and symbols
 EmitWord(Count+19);
 if aACFlag then begin
  EmitByte(aIndex+16);
 end else begin
  EmitByte(aIndex);
 end;
 for Index:=1 to PasLLMJPEGHuffmanCodeLengthCount do begin
  EmitByte(fHuffmanBits[aTableIndex,Index]);
 end;
 for Index:=0 to Count-1 do begin
  EmitByte(fHuffmanValues[aTableIndex,Index]);
 end;

end;

// Writes the luminance Huffman tables and, with color, the chrominance tables
procedure TPasLLMJPEGEncoder.EmitDHTs;
begin
 EmitDHT(0,0,false);
 EmitDHT(2,0,true);
 if fCountComponents=3 then begin
  EmitDHT(1,1,false);
  EmitDHT(3,1,true);
 end;
end;

// Writes the header of the single scan over all components
procedure TPasLLMJPEGEncoder.EmitSOS;
const MarkerSOS=$da;
var ComponentIndex:TPasLLMInt32;
begin
 EmitMarker(MarkerSOS);
 EmitWord((2*fCountComponents)+6);
 EmitByte(fCountComponents);
 for ComponentIndex:=0 to fCountComponents-1 do begin
  EmitByte(ComponentIndex+1);
  if ComponentIndex=0 then begin
   EmitByte(0);
  end else begin
   EmitByte($11);
  end;
 end;
 EmitByte(0);
 EmitByte(63);
 EmitByte(0);
end;

// Writes all headers in front of the entropy-coded data
procedure TPasLLMJPEGEncoder.EmitMarkers;
const MarkerSOI=$d8;
begin
 EmitMarker(MarkerSOI);
 EmitJFIFApp0;
 EmitDQT;
 EmitSOF;
 EmitDHTs;
 EmitSOS;
end;

// Converts RGBA pixels into luminance samples
procedure TPasLLMJPEGEncoder.ConvertRGBAToY(const aDestinationY,aSource:PPasLLMUInt8Array;const aCount:TPasLLMInt32);
const YR=19595;
      YG=38470;
      YB=7471;
var Index:TPasLLMInt32;
    Source:PPasLLMUInt8Array;
begin
 for Index:=0 to aCount-1 do begin
  Source:=@aSource^[Index*4];
  aDestinationY^[Index]:=ClampToByte(ShiftRight((((Source^[0]*YR)+(Source^[1]*YG))+(Source^[2]*YB))+32768,16));
 end;
end;

// Converts RGBA pixels into luminance and chrominance samples, in the libjpeg-compatible mode with the rounding of
// libjpeg, which adds one half minus one unit to the chrominance
procedure TPasLLMJPEGEncoder.ConvertRGBAToYCbCr(const aDestinationY,aDestinationCb,aDestinationCr,aSource:PPasLLMUInt8Array;const aCount:TPasLLMInt32);
const YR=19595;
      YG=38470;
      YB=7471;
      CbR=-11059;
      CbG=-21709;
      CbB=32768;
      CrR=32768;
      CrG=-27439;
      CrB=-5329;
      ChromaOffset=128 shl 16;
var Index,Red,Green,Blue:TPasLLMInt32;
    Source:PPasLLMUInt8Array;
begin
 if fLibJPEGCompatible then begin
  for Index:=0 to aCount-1 do begin
   Source:=@aSource^[Index*4];
   Red:=Source^[0];
   Green:=Source^[1];
   Blue:=Source^[2];
   aDestinationY^[Index]:=((((Red*YR)+(Green*YG))+(Blue*YB))+32768) shr 16;
   aDestinationCb^[Index]:=(((((Red*CbR)+(Green*CbG))+(Blue*CbB))+ChromaOffset)+32767) shr 16;
   aDestinationCr^[Index]:=(((((Red*CrR)+(Green*CrG))+(Blue*CrB))+ChromaOffset)+32767) shr 16;
  end;
 end else begin
  for Index:=0 to aCount-1 do begin
   Source:=@aSource^[Index*4];
   Red:=Source^[0];
   Green:=Source^[1];
   Blue:=Source^[2];
   aDestinationY^[Index]:=ClampToByte(ShiftRight((((Red*YR)+(Green*YG))+(Blue*YB))+32768,16));
   aDestinationCb^[Index]:=ClampToByte(128+ShiftRight((((Red*CbR)+(Green*CbG))+(Blue*CbB))+32768,16));
   aDestinationCr^[Index]:=ClampToByte(128+ShiftRight((((Red*CrR)+(Green*CrG))+(Blue*CrB))+32768,16));
  end;
 end;
end;

// Derives the codes and code lengths per symbol from the code counts and symbols of a Huffman table
procedure TPasLLMJPEGEncoder.ComputeHuffmanTable(const aTableIndex:TPasLLMInt32);
var Index,CodeLength,LastPosition,CurrentSize,Position:TPasLLMInt32;
    HuffmanSizes:array[0..PasLLMJPEGHuffmanSymbolCount] of TPasLLMUInt8;
    HuffmanCodes:array[0..PasLLMJPEGHuffmanSymbolCount] of TPasLLMUInt32;
    Code:TPasLLMUInt32;
begin

 // Code length of every code in code order
 FillChar(HuffmanCodes,SizeOf(HuffmanCodes),#0);
 Position:=0;
 for CodeLength:=1 to PasLLMJPEGHuffmanCodeLengthCount do begin
  for Index:=1 to fHuffmanBits[aTableIndex,CodeLength] do begin
   HuffmanSizes[Position]:=CodeLength;
   inc(Position);
  end;
 end;
 HuffmanSizes[Position]:=0;
 LastPosition:=Position;

 // Canonical codes
 Code:=0;
 CurrentSize:=HuffmanSizes[0];
 Position:=0;
 while HuffmanSizes[Position]<>0 do begin
  while HuffmanSizes[Position]=CurrentSize do begin
   HuffmanCodes[Position]:=Code;
   inc(Position);
   inc(Code);
  end;
  Code:=Code shl 1;
  inc(CurrentSize);
 end;

 // Codes and lengths indexed by symbol
 FillChar(fHuffmanCodes[aTableIndex],SizeOf(fHuffmanCodes[aTableIndex]),#0);
 FillChar(fHuffmanCodeSizes[aTableIndex],SizeOf(fHuffmanCodeSizes[aTableIndex]),#0);
 for Position:=0 to LastPosition-1 do begin
  fHuffmanCodes[aTableIndex,fHuffmanValues[aTableIndex,Position]]:=HuffmanCodes[Position];
  fHuffmanCodeSizes[aTableIndex,fHuffmanValues[aTableIndex,Position]]:=HuffmanSizes[Position];
 end;

end;

// Resets the bit buffer, the DC predictors and the MCU row for a pass over the image
function TPasLLMJPEGEncoder.InitFirstPass:boolean;
begin
 fBitsBuffer:=0;
 fBitsBufferSize:=0;
 FillChar(fLastDCValues,SizeOf(fLastDCValues),#0);
 fMCUYOffset:=0;
 fChromaValidRows:=8;
 fPassIndex:=1;
 result:=true;
end;

// Builds the codes of the final tables and writes the headers before the entropy-coded data
function TPasLLMJPEGEncoder.InitSecondPass:boolean;
begin
 ComputeHuffmanTable(0);
 ComputeHuffmanTable(2);
 if fCountComponents>1 then begin
  ComputeHuffmanTable(1);
  ComputeHuffmanTable(3);
 end;
 InitFirstPass;
 EmitMarkers;
 fPassIndex:=2;
 result:=true;
end;

// Scales a standard quantization table to the quality like libjpeg with baseline limits
procedure TPasLLMJPEGEncoder.ComputeQuantizationTable(const aTableIndex:TPasLLMInt32;const aSource:array of TPasLLMInt16);
var Scale,Index,Value:TPasLLMInt32;
begin
 if fQuality<50 then begin
  Scale:=5000 div fQuality;
 end else begin
  Scale:=200-(fQuality*2);
 end;
 for Index:=0 to PasLLMJPEGBlockSize-1 do begin
  Value:=((aSource[Index]*Scale)+50) div 100;
  if Value<1 then begin
   Value:=1;
  end else if Value>255 then begin
   Value:=255;
  end;
  fQuantizationTables[aTableIndex,Index]:=Value;
 end;
end;

// Sets the sampling of the components, the MCU geometry, the buffers and the tables for the image
function TPasLLMJPEGEncoder.Setup(const aWidth,aHeight:TPasLLMInt32):boolean;
begin

 // Components and MCU size of the block encoding mode
 case fBlockEncodingMode of
  0:begin
   // Greyscale
   fCountComponents:=1;
   fComponentHorizontalSamples[0]:=1;
   fComponentVerticalSamples[0]:=1;
   fMCUWidth:=8;
   fMCUHeight:=8;
  end;
  1:begin
   // 4:4:4
   fCountComponents:=3;
   fComponentHorizontalSamples[0]:=1;
   fComponentVerticalSamples[0]:=1;
   fComponentHorizontalSamples[1]:=1;
   fComponentVerticalSamples[1]:=1;
   fComponentHorizontalSamples[2]:=1;
   fComponentVerticalSamples[2]:=1;
   fMCUWidth:=8;
   fMCUHeight:=8;
  end;
  2:begin
   // 4:2:2
   fCountComponents:=3;
   fComponentHorizontalSamples[0]:=2;
   fComponentVerticalSamples[0]:=1;
   fComponentHorizontalSamples[1]:=1;
   fComponentVerticalSamples[1]:=1;
   fComponentHorizontalSamples[2]:=1;
   fComponentVerticalSamples[2]:=1;
   fMCUWidth:=16;
   fMCUHeight:=8;
  end;
  else begin
   // 4:2:0
   fCountComponents:=3;
   fComponentHorizontalSamples[0]:=2;
   fComponentVerticalSamples[0]:=2;
   fComponentHorizontalSamples[1]:=1;
   fComponentVerticalSamples[1]:=1;
   fComponentHorizontalSamples[2]:=1;
   fComponentVerticalSamples[2]:=1;
   fMCUWidth:=16;
   fMCUHeight:=16;
  end;
 end;

 // Image geometry in whole MCUs
 fImageWidth:=aWidth;
 fImageHeight:=aHeight;
 fImageWidthMCU:=((fImageWidth+fMCUWidth)-1) and not (fMCUWidth-1);
 fImageHeightMCU:=((fImageHeight+fMCUHeight)-1) and not (fMCUHeight-1);
 fMCUsPerRow:=fImageWidthMCU div fMCUWidth;

 // Sample rows of one MCU row for all three components
 fMCUChannelSize:=TPasLLMSizeInt(fImageWidthMCU)*fMCUHeight;
 if length(fMCUChannels)<(fMCUChannelSize*3) then begin
  SetLength(fMCUChannels,fMCUChannelSize*3);
 end;

 // Quantization tables
 ComputeQuantizationTable(0,PasLLMJPEGStandardLuminanceQuantizationTable);
 if fNoChromaDiscrimination then begin
  ComputeQuantizationTable(1,PasLLMJPEGStandardLuminanceQuantizationTable);
 end else begin
  ComputeQuantizationTable(1,PasLLMJPEGStandardChrominanceQuantizationTable);
 end;

 // Count symbols in a first pass, or start right away with the standard Huffman tables
 fCompressedDataPosition:=0;
 if fTwoPass then begin
  FillChar(fHuffmanCounts,SizeOf(fHuffmanCounts),#0);
  InitFirstPass;
 end else begin
  FillChar(fHuffmanBits,SizeOf(fHuffmanBits),#0);
  FillChar(fHuffmanValues,SizeOf(fHuffmanValues),#0);
  Move(PasLLMJPEGStandardDCLuminanceBits,fHuffmanBits[0],SizeOf(PasLLMJPEGStandardDCLuminanceBits));
  Move(PasLLMJPEGStandardDCLuminanceValues,fHuffmanValues[0],SizeOf(PasLLMJPEGStandardDCLuminanceValues));
  Move(PasLLMJPEGStandardACLuminanceBits,fHuffmanBits[2],SizeOf(PasLLMJPEGStandardACLuminanceBits));
  Move(PasLLMJPEGStandardACLuminanceValues,fHuffmanValues[2],SizeOf(PasLLMJPEGStandardACLuminanceValues));
  Move(PasLLMJPEGStandardDCChrominanceBits,fHuffmanBits[1],SizeOf(PasLLMJPEGStandardDCChrominanceBits));
  Move(PasLLMJPEGStandardDCChrominanceValues,fHuffmanValues[1],SizeOf(PasLLMJPEGStandardDCChrominanceValues));
  Move(PasLLMJPEGStandardACChrominanceBits,fHuffmanBits[3],SizeOf(PasLLMJPEGStandardACChrominanceBits));
  Move(PasLLMJPEGStandardACChrominanceValues,fHuffmanValues[3],SizeOf(PasLLMJPEGStandardACChrominanceValues));
  if not InitSecondPass then begin
   result:=false;
   exit;
  end;
 end;
 result:=true;

end;

// Appends up to 16 bits to the entropy-coded data, with a zero byte after each $ff
procedure TPasLLMJPEGEncoder.PutBits(const aBits,aLength:TPasLLMUInt32);
var Value:TPasLLMUInt32;
begin
 inc(fBitsBufferSize,aLength);
 fBitsBuffer:=fBitsBuffer or (aBits shl (24-fBitsBufferSize));
 while fBitsBufferSize>=8 do begin
  Value:=(fBitsBuffer shr 16) and $ff;
  EmitByte(Value);
  if Value=$ff then begin
   EmitByte(0);
  end;
  fBitsBuffer:=fBitsBuffer shl 8;
  dec(fBitsBufferSize,8);
 end;
end;

// Copies an 8x8 block of a component at full resolution
procedure TPasLLMJPEGEncoder.LoadBlock8x8(const aBlockX,aBlockY,aComponent:TPasLLMInt32);
var RowIndex:TPasLLMInt32;
    Source:PPasLLMUInt8Array;
begin
 Source:=@fMCUChannels[((fMCUChannelSize*aComponent)+((TPasLLMSizeInt(aBlockY)*8)*fImageWidthMCU))+(aBlockX*8)];
 for RowIndex:=0 to 7 do begin
  Move(Source^[TPasLLMSizeInt(RowIndex)*fImageWidthMCU],fSamples8Bit[RowIndex*8],8);
 end;
end;

// Averages 16x16 samples into an 8x8 block with a bias alternating per row
procedure TPasLLMJPEGEncoder.LoadBlock16x8(const aBlockX,aComponent:TPasLLMInt32);
var BiasA,BiasB,RowIndex,ColumnIndex,Swap:TPasLLMInt32;
    Source0,Source1:PPasLLMUInt8Array;
begin
 BiasA:=0;
 BiasB:=2;
 for RowIndex:=0 to 7 do begin

  Source0:=@fMCUChannels[((fMCUChannelSize*aComponent)+((TPasLLMSizeInt(RowIndex)*2)*fImageWidthMCU))+(aBlockX*16)];
  Source1:=@Source0^[fImageWidthMCU];
  for ColumnIndex:=0 to 3 do begin
   fSamples8Bit[(RowIndex*8)+(ColumnIndex*2)]:=((((Source0^[ColumnIndex*4]+Source0^[(ColumnIndex*4)+1])+
                                                  Source1^[ColumnIndex*4])+Source1^[(ColumnIndex*4)+1])+BiasA) shr 2;
   fSamples8Bit[((RowIndex*8)+(ColumnIndex*2))+1]:=((((Source0^[(ColumnIndex*4)+2]+Source0^[(ColumnIndex*4)+3])+
                                                      Source1^[(ColumnIndex*4)+2])+Source1^[(ColumnIndex*4)+3])+BiasB) shr 2;
  end;

  Swap:=BiasA;
  BiasA:=BiasB;
  BiasB:=Swap;

 end;
end;

// Averages 16x8 samples horizontally into an 8x8 block
procedure TPasLLMJPEGEncoder.LoadBlock16x8x8(const aBlockX,aComponent:TPasLLMInt32);
var RowIndex,ColumnIndex:TPasLLMInt32;
    Source:PPasLLMUInt8Array;
begin
 for RowIndex:=0 to 7 do begin
  Source:=@fMCUChannels[((fMCUChannelSize*aComponent)+(TPasLLMSizeInt(RowIndex)*fImageWidthMCU))+(aBlockX*16)];
  for ColumnIndex:=0 to 7 do begin
   fSamples8Bit[(RowIndex*8)+ColumnIndex]:=(Source^[ColumnIndex*2]+Source^[(ColumnIndex*2)+1]) shr 1;
  end;
 end;
end;

// Averages 16x16 samples into an 8x8 block like the 2:1 by 2:1 downsampling of libjpeg: the bias alternates
// between 1 and 2 per output column, and rows below the image repeat the last row of averaged samples
procedure TPasLLMJPEGEncoder.LoadBlock16x8LibJPEG(const aBlockX,aComponent:TPasLLMInt32);
var RowIndex,SourceRow,ColumnIndex:TPasLLMInt32;
    Source0,Source1:PPasLLMUInt8Array;
begin
 for RowIndex:=0 to 7 do begin
  if RowIndex<fChromaValidRows then begin
   SourceRow:=RowIndex*2;
  end else begin
   SourceRow:=(fChromaValidRows-1)*2;
  end;
  Source0:=@fMCUChannels[((fMCUChannelSize*aComponent)+(TPasLLMSizeInt(SourceRow)*fImageWidthMCU))+(aBlockX*16)];
  Source1:=@Source0^[fImageWidthMCU];
  for ColumnIndex:=0 to 7 do begin
   fSamples8Bit[(RowIndex*8)+ColumnIndex]:=((((Source0^[ColumnIndex*2]+Source0^[(ColumnIndex*2)+1])+
                                               Source1^[ColumnIndex*2])+Source1^[(ColumnIndex*2)+1])+(1+(ColumnIndex and 1))) shr 2;
  end;
 end;
end;

// Averages 16x8 samples horizontally like the 2:1 horizontal downsampling of libjpeg, with a bias alternating
// between 0 and 1 per output column
procedure TPasLLMJPEGEncoder.LoadBlock16x8x8LibJPEG(const aBlockX,aComponent:TPasLLMInt32);
var RowIndex,ColumnIndex:TPasLLMInt32;
    Source:PPasLLMUInt8Array;
begin
 for RowIndex:=0 to 7 do begin
  Source:=@fMCUChannels[((fMCUChannelSize*aComponent)+(TPasLLMSizeInt(RowIndex)*fImageWidthMCU))+(aBlockX*16)];
  for ColumnIndex:=0 to 7 do begin
   fSamples8Bit[(RowIndex*8)+ColumnIndex]:=((Source^[ColumnIndex*2]+Source^[(ColumnIndex*2)+1])+(ColumnIndex and 1)) shr 1;
  end;
 end;
end;

// Integer forward DCT with 16-bit products, rows then columns; the result has the scaling of the quantization
// tables
procedure TPasLLMJPEGEncoder.DCT2D;
const RowBits=2;
      Shift0=PasLLMJPEGConstantBits-RowBits;
      Shift0Add=1 shl (Shift0-1);
      Shift1=RowBits+3;
      Shift1Add=1 shl (Shift1-1);
      Shift2=(PasLLMJPEGConstantBits+RowBits)+3;
      Shift2Add=1 shl (Shift2-1);
var Sample0,Sample1,Sample2,Sample3,Sample4,Sample5,Sample6,Sample7,
    Temp0,Temp1,Temp2,Temp3,Temp4,Temp5,Temp6,Temp7,Temp10,Temp11,Temp12,Temp13,
    Term1,Term2,Term3,Term4,Term5,Index:TPasLLMInt32;
    Source:PPasLLMUInt8Array;
    Work:PPasLLMInt32Array;
    Destination:PPasLLMJPEGBlockWords;
begin

 // Rows
 for Index:=0 to 7 do begin

  Source:=@fSamples8Bit[Index*8];
  Sample0:=TPasLLMInt32(Source^[0])-128;
  Sample1:=TPasLLMInt32(Source^[1])-128;
  Sample2:=TPasLLMInt32(Source^[2])-128;
  Sample3:=TPasLLMInt32(Source^[3])-128;
  Sample4:=TPasLLMInt32(Source^[4])-128;
  Sample5:=TPasLLMInt32(Source^[5])-128;
  Sample6:=TPasLLMInt32(Source^[6])-128;
  Sample7:=TPasLLMInt32(Source^[7])-128;

  Temp0:=Sample0+Sample7;
  Temp7:=Sample0-Sample7;
  Temp1:=Sample1+Sample6;
  Temp6:=Sample1-Sample6;
  Temp2:=Sample2+Sample5;
  Temp5:=Sample2-Sample5;
  Temp3:=Sample3+Sample4;
  Temp4:=Sample3-Sample4;
  Temp10:=Temp0+Temp3;
  Temp13:=Temp0-Temp3;
  Temp11:=Temp1+Temp2;
  Temp12:=Temp1-Temp2;

  Term1:=TPasLLMInt16(Temp12+Temp13)*TPasLLMInt32(PasLLMJPEGFix0541196100);
  Sample2:=Term1+(TPasLLMInt16(Temp13)*TPasLLMInt32(PasLLMJPEGFix0765366865));
  Sample6:=Term1+(TPasLLMInt16(Temp12)*TPasLLMInt32(-PasLLMJPEGFix1847759065));
  Term1:=Temp4+Temp7;
  Term2:=Temp5+Temp6;
  Term3:=Temp4+Temp6;
  Term4:=Temp5+Temp7;
  Term5:=TPasLLMInt16(Term3+Term4)*TPasLLMInt32(PasLLMJPEGFix1175875602);
  Temp4:=TPasLLMInt16(Temp4)*TPasLLMInt32(PasLLMJPEGFix0298631336);
  Temp5:=TPasLLMInt16(Temp5)*TPasLLMInt32(PasLLMJPEGFix2053119869);
  Temp6:=TPasLLMInt16(Temp6)*TPasLLMInt32(PasLLMJPEGFix3072711026);
  Temp7:=TPasLLMInt16(Temp7)*TPasLLMInt32(PasLLMJPEGFix1501321110);
  Term1:=TPasLLMInt16(Term1)*TPasLLMInt32(-PasLLMJPEGFix0899976223);
  Term2:=TPasLLMInt16(Term2)*TPasLLMInt32(-PasLLMJPEGFix2562915447);
  Term3:=(TPasLLMInt16(Term3)*TPasLLMInt32(-PasLLMJPEGFix1961570560))+Term5;
  Term4:=(TPasLLMInt16(Term4)*TPasLLMInt32(-PasLLMJPEGFix0390180644))+Term5;
  Sample0:=Temp10+Temp11;
  Sample1:=(Temp7+Term1)+Term4;
  Sample3:=(Temp6+Term2)+Term3;
  Sample4:=Temp10-Temp11;
  Sample5:=(Temp5+Term2)+Term4;
  Sample7:=(Temp4+Term1)+Term3;

  Work:=@fSamples32Bit[Index*8];
  Work^[0]:=Sample0 shl RowBits;
  Work^[1]:=ShiftRight(Sample1+Shift0Add,Shift0);
  Work^[2]:=ShiftRight(Sample2+Shift0Add,Shift0);
  Work^[3]:=ShiftRight(Sample3+Shift0Add,Shift0);
  Work^[4]:=Sample4 shl RowBits;
  Work^[5]:=ShiftRight(Sample5+Shift0Add,Shift0);
  Work^[6]:=ShiftRight(Sample6+Shift0Add,Shift0);
  Work^[7]:=ShiftRight(Sample7+Shift0Add,Shift0);

 end;

 // Columns
 Destination:=@fSamples16Bit;
 for Index:=0 to 7 do begin

  Sample0:=fSamples32Bit[Index];
  Sample1:=fSamples32Bit[8+Index];
  Sample2:=fSamples32Bit[16+Index];
  Sample3:=fSamples32Bit[24+Index];
  Sample4:=fSamples32Bit[32+Index];
  Sample5:=fSamples32Bit[40+Index];
  Sample6:=fSamples32Bit[48+Index];
  Sample7:=fSamples32Bit[56+Index];

  Temp0:=Sample0+Sample7;
  Temp7:=Sample0-Sample7;
  Temp1:=Sample1+Sample6;
  Temp6:=Sample1-Sample6;
  Temp2:=Sample2+Sample5;
  Temp5:=Sample2-Sample5;
  Temp3:=Sample3+Sample4;
  Temp4:=Sample3-Sample4;
  Temp10:=Temp0+Temp3;
  Temp13:=Temp0-Temp3;
  Temp11:=Temp1+Temp2;
  Temp12:=Temp1-Temp2;

  Term1:=TPasLLMInt16(Temp12+Temp13)*TPasLLMInt32(PasLLMJPEGFix0541196100);
  Sample2:=Term1+(TPasLLMInt16(Temp13)*TPasLLMInt32(PasLLMJPEGFix0765366865));
  Sample6:=Term1+(TPasLLMInt16(Temp12)*TPasLLMInt32(-PasLLMJPEGFix1847759065));
  Term1:=Temp4+Temp7;
  Term2:=Temp5+Temp6;
  Term3:=Temp4+Temp6;
  Term4:=Temp5+Temp7;
  Term5:=TPasLLMInt16(Term3+Term4)*TPasLLMInt32(PasLLMJPEGFix1175875602);
  Temp4:=TPasLLMInt16(Temp4)*TPasLLMInt32(PasLLMJPEGFix0298631336);
  Temp5:=TPasLLMInt16(Temp5)*TPasLLMInt32(PasLLMJPEGFix2053119869);
  Temp6:=TPasLLMInt16(Temp6)*TPasLLMInt32(PasLLMJPEGFix3072711026);
  Temp7:=TPasLLMInt16(Temp7)*TPasLLMInt32(PasLLMJPEGFix1501321110);
  Term1:=TPasLLMInt16(Term1)*TPasLLMInt32(-PasLLMJPEGFix0899976223);
  Term2:=TPasLLMInt16(Term2)*TPasLLMInt32(-PasLLMJPEGFix2562915447);
  Term3:=(TPasLLMInt16(Term3)*TPasLLMInt32(-PasLLMJPEGFix1961570560))+Term5;
  Term4:=(TPasLLMInt16(Term4)*TPasLLMInt32(-PasLLMJPEGFix0390180644))+Term5;
  Sample0:=Temp10+Temp11;
  Sample1:=(Temp7+Term1)+Term4;
  Sample3:=(Temp6+Term2)+Term3;
  Sample4:=Temp10-Temp11;
  Sample5:=(Temp5+Term2)+Term4;
  Sample7:=(Temp4+Term1)+Term3;

  Destination^[Index]:=ShiftRight(Sample0+Shift1Add,Shift1);
  Destination^[8+Index]:=ShiftRight(Sample1+Shift2Add,Shift2);
  Destination^[16+Index]:=ShiftRight(Sample2+Shift2Add,Shift2);
  Destination^[24+Index]:=ShiftRight(Sample3+Shift2Add,Shift2);
  Destination^[32+Index]:=ShiftRight(Sample4+Shift1Add,Shift1);
  Destination^[40+Index]:=ShiftRight(Sample5+Shift2Add,Shift2);
  Destination^[48+Index]:=ShiftRight(Sample6+Shift2Add,Shift2);
  Destination^[56+Index]:=ShiftRight(Sample7+Shift2Add,Shift2);

 end;

end;

// Integer forward DCT of libjpeg (rows then columns, 32-bit products); the result is scaled up by eight
procedure TPasLLMJPEGEncoder.ForwardDCTLibJPEG;
var Temp0,Temp1,Temp2,Temp3,Temp4,Temp5,Temp6,Temp7,Temp10,Temp11,Temp12,Temp13,
    Term1,Term2,Term3,Term4,Term5,Index:TPasLLMInt32;
    Data:PPasLLMInt32Array;
begin

 // Level shift
 for Index:=0 to PasLLMJPEGBlockSize-1 do begin
  fSamples32Bit[Index]:=TPasLLMInt32(fSamples8Bit[Index])-128;
 end;

 // Rows
 for Index:=0 to 7 do begin

  Data:=@fSamples32Bit[Index*8];
  Temp0:=Data^[0]+Data^[7];
  Temp7:=Data^[0]-Data^[7];
  Temp1:=Data^[1]+Data^[6];
  Temp6:=Data^[1]-Data^[6];
  Temp2:=Data^[2]+Data^[5];
  Temp5:=Data^[2]-Data^[5];
  Temp3:=Data^[3]+Data^[4];
  Temp4:=Data^[3]-Data^[4];

  Temp10:=Temp0+Temp3;
  Temp13:=Temp0-Temp3;
  Temp11:=Temp1+Temp2;
  Temp12:=Temp1-Temp2;
  Data^[0]:=(Temp10+Temp11) shl PasLLMJPEGPass1Bits;
  Data^[4]:=(Temp10-Temp11) shl PasLLMJPEGPass1Bits;
  Term1:=(Temp12+Temp13)*PasLLMJPEGFix0541196100;
  Data^[2]:=Descale(Term1+(Temp13*PasLLMJPEGFix0765366865),PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);
  Data^[6]:=Descale(Term1+(Temp12*(-PasLLMJPEGFix1847759065)),PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);

  Term1:=Temp4+Temp7;
  Term2:=Temp5+Temp6;
  Term3:=Temp4+Temp6;
  Term4:=Temp5+Temp7;
  Term5:=(Term3+Term4)*PasLLMJPEGFix1175875602;
  Temp4:=Temp4*PasLLMJPEGFix0298631336;
  Temp5:=Temp5*PasLLMJPEGFix2053119869;
  Temp6:=Temp6*PasLLMJPEGFix3072711026;
  Temp7:=Temp7*PasLLMJPEGFix1501321110;
  Term1:=Term1*(-PasLLMJPEGFix0899976223);
  Term2:=Term2*(-PasLLMJPEGFix2562915447);
  Term3:=(Term3*(-PasLLMJPEGFix1961570560))+Term5;
  Term4:=(Term4*(-PasLLMJPEGFix0390180644))+Term5;
  Data^[7]:=Descale((Temp4+Term1)+Term3,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);
  Data^[5]:=Descale((Temp5+Term2)+Term4,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);
  Data^[3]:=Descale((Temp6+Term2)+Term3,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);
  Data^[1]:=Descale((Temp7+Term1)+Term4,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);

 end;

 // Columns
 for Index:=0 to 7 do begin

  Data:=@fSamples32Bit[Index];
  Temp0:=Data^[0]+Data^[56];
  Temp7:=Data^[0]-Data^[56];
  Temp1:=Data^[8]+Data^[48];
  Temp6:=Data^[8]-Data^[48];
  Temp2:=Data^[16]+Data^[40];
  Temp5:=Data^[16]-Data^[40];
  Temp3:=Data^[24]+Data^[32];
  Temp4:=Data^[24]-Data^[32];

  Temp10:=Temp0+Temp3;
  Temp13:=Temp0-Temp3;
  Temp11:=Temp1+Temp2;
  Temp12:=Temp1-Temp2;
  Data^[0]:=Descale(Temp10+Temp11,PasLLMJPEGPass1Bits);
  Data^[32]:=Descale(Temp10-Temp11,PasLLMJPEGPass1Bits);
  Term1:=(Temp12+Temp13)*PasLLMJPEGFix0541196100;
  Data^[16]:=Descale(Term1+(Temp13*PasLLMJPEGFix0765366865),PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits);
  Data^[48]:=Descale(Term1+(Temp12*(-PasLLMJPEGFix1847759065)),PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits);

  Term1:=Temp4+Temp7;
  Term2:=Temp5+Temp6;
  Term3:=Temp4+Temp6;
  Term4:=Temp5+Temp7;
  Term5:=(Term3+Term4)*PasLLMJPEGFix1175875602;
  Temp4:=Temp4*PasLLMJPEGFix0298631336;
  Temp5:=Temp5*PasLLMJPEGFix2053119869;
  Temp6:=Temp6*PasLLMJPEGFix3072711026;
  Temp7:=Temp7*PasLLMJPEGFix1501321110;
  Term1:=Term1*(-PasLLMJPEGFix0899976223);
  Term2:=Term2*(-PasLLMJPEGFix2562915447);
  Term3:=(Term3*(-PasLLMJPEGFix1961570560))+Term5;
  Term4:=(Term4*(-PasLLMJPEGFix0390180644))+Term5;
  Data^[56]:=Descale((Temp4+Term1)+Term3,PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits);
  Data^[40]:=Descale((Temp5+Term2)+Term4,PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits);
  Data^[24]:=Descale((Temp6+Term2)+Term3,PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits);
  Data^[8]:=Descale((Temp7+Term1)+Term4,PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits);

 end;

end;

// Quantizes the transformed block into coefficients in zigzag order; values are rounded half away from zero.
// The libjpeg-compatible transform is scaled by eight, so its divisors are scaled alike.
procedure TPasLLMJPEGEncoder.LoadQuantizedCoefficients(const aComponentIndex:TPasLLMInt32);
var TableIndex,Index,Value,Quantizer:TPasLLMInt32;
begin
 if aComponentIndex>0 then begin
  TableIndex:=1;
 end else begin
  TableIndex:=0;
 end;
 for Index:=0 to PasLLMJPEGBlockSize-1 do begin

  if fLibJPEGCompatible then begin
   Value:=fSamples32Bit[PasLLMJPEGNaturalOrder[Index]];
   Quantizer:=fQuantizationTables[TableIndex,Index] shl 3;
  end else begin
   Value:=fSamples16Bit[PasLLMJPEGNaturalOrder[Index]];
   Quantizer:=fQuantizationTables[TableIndex,Index];
  end;

  if Value<0 then begin
   Value:=(Quantizer shr 1)-Value;
   if Value<Quantizer then begin
    fCoefficients[Index]:=0;
   end else begin
    fCoefficients[Index]:=-(Value div Quantizer);
   end;
  end else begin
   inc(Value,Quantizer shr 1);
   if Value<Quantizer then begin
    fCoefficients[Index]:=0;
   end else begin
    fCoefficients[Index]:=Value div Quantizer;
   end;
  end;

 end;
end;

// Counts the DC difference categories and the run/size symbols of the block for the optimized tables
procedure TPasLLMJPEGEncoder.CodeCoefficientsPassOne(const aComponentIndex:TPasLLMInt32);
var Index,RunLength,CountBits,Value,DCTable,ACTable:TPasLLMInt32;
begin

 // Tables of the component
 if aComponentIndex<>0 then begin
  DCTable:=1;
  ACTable:=3;
 end else begin
  DCTable:=0;
  ACTable:=2;
 end;

 // DC difference
 Value:=fCoefficients[0]-fLastDCValues[aComponentIndex];
 fLastDCValues[aComponentIndex]:=fCoefficients[0];
 if Value<0 then begin
  Value:=-Value;
 end;
 CountBits:=0;
 while Value<>0 do begin
  inc(CountBits);
  Value:=Value shr 1;
 end;
 inc(fHuffmanCounts[DCTable,CountBits]);

 // AC run lengths and sizes
 RunLength:=0;
 for Index:=1 to PasLLMJPEGBlockSize-1 do begin
  Value:=fCoefficients[Index];
  if Value=0 then begin
   inc(RunLength);
  end else begin
   while RunLength>=16 do begin
    inc(fHuffmanCounts[ACTable,$f0]);
    dec(RunLength,16);
   end;
   if Value<0 then begin
    Value:=-Value;
   end;
   CountBits:=1;
   Value:=Value shr 1;
   while Value<>0 do begin
    inc(CountBits);
    Value:=Value shr 1;
   end;
   inc(fHuffmanCounts[ACTable,(RunLength shl 4)+CountBits]);
   RunLength:=0;
  end;
 end;
 if RunLength<>0 then begin
  inc(fHuffmanCounts[ACTable,0]);
 end;

end;

// Writes the Huffman-coded DC difference and AC run/size symbols with their extra bits
procedure TPasLLMJPEGEncoder.CodeCoefficientsPassTwo(const aComponentIndex:TPasLLMInt32);
var Index,RunLength,CountBits,Value,Bits,DCTable,ACTable,Symbol:TPasLLMInt32;
begin

 // Tables of the component
 if aComponentIndex=0 then begin
  DCTable:=0;
  ACTable:=2;
 end else begin
  DCTable:=1;
  ACTable:=3;
 end;

 // DC difference
 Value:=fCoefficients[0]-fLastDCValues[aComponentIndex];
 Bits:=Value;
 fLastDCValues[aComponentIndex]:=fCoefficients[0];
 if Value<0 then begin
  Value:=-Value;
  dec(Bits);
 end;
 CountBits:=0;
 while Value<>0 do begin
  inc(CountBits);
  Value:=Value shr 1;
 end;
 PutBits(fHuffmanCodes[DCTable,CountBits],fHuffmanCodeSizes[DCTable,CountBits]);
 if CountBits<>0 then begin
  PutBits(TPasLLMUInt32(Bits) and ((TPasLLMUInt32(1) shl CountBits)-1),CountBits);
 end;

 // AC run lengths and sizes
 RunLength:=0;
 for Index:=1 to PasLLMJPEGBlockSize-1 do begin
  Value:=fCoefficients[Index];
  if Value=0 then begin
   inc(RunLength);
  end else begin

   while RunLength>=16 do begin
    PutBits(fHuffmanCodes[ACTable,$f0],fHuffmanCodeSizes[ACTable,$f0]);
    dec(RunLength,16);
   end;

   Bits:=Value;
   if Value<0 then begin
    Value:=-Value;
    dec(Bits);
   end;
   CountBits:=1;
   Value:=Value shr 1;
   while Value<>0 do begin
    inc(CountBits);
    Value:=Value shr 1;
   end;

   Symbol:=(RunLength shl 4)+CountBits;
   PutBits(fHuffmanCodes[ACTable,Symbol],fHuffmanCodeSizes[ACTable,Symbol]);
   PutBits(TPasLLMUInt32(Bits) and ((TPasLLMUInt32(1) shl CountBits)-1),CountBits);
   RunLength:=0;

  end;
 end;
 if RunLength<>0 then begin
  PutBits(fHuffmanCodes[ACTable,0],fHuffmanCodeSizes[ACTable,0]);
 end;

end;

// Transforms, quantizes and counts or writes the loaded block
procedure TPasLLMJPEGEncoder.CodeBlock(const aComponentIndex:TPasLLMInt32);
begin
 if fLibJPEGCompatible then begin
  ForwardDCTLibJPEG;
 end else begin
  DCT2D;
 end;
 LoadQuantizedCoefficients(aComponentIndex);
 if fPassIndex=1 then begin
  CodeCoefficientsPassOne(aComponentIndex);
 end else begin
  CodeCoefficientsPassTwo(aComponentIndex);
 end;
end;

// Codes all MCUs of the buffered MCU row in the interleaved block order of the sampling
procedure TPasLLMJPEGEncoder.ProcessMCURow;
var Index:TPasLLMInt32;
begin
 if fCountComponents=1 then begin
  for Index:=0 to fMCUsPerRow-1 do begin
   LoadBlock8x8(Index,0,0);
   CodeBlock(0);
  end;
 end else if (fComponentHorizontalSamples[0]=1) and (fComponentVerticalSamples[0]=1) then begin
  for Index:=0 to fMCUsPerRow-1 do begin
   LoadBlock8x8(Index,0,0);
   CodeBlock(0);
   LoadBlock8x8(Index,0,1);
   CodeBlock(1);
   LoadBlock8x8(Index,0,2);
   CodeBlock(2);
  end;
 end else if (fComponentHorizontalSamples[0]=2) and (fComponentVerticalSamples[0]=1) then begin
  for Index:=0 to fMCUsPerRow-1 do begin
   LoadBlock8x8(Index*2,0,0);
   CodeBlock(0);
   LoadBlock8x8((Index*2)+1,0,0);
   CodeBlock(0);
   if fLibJPEGCompatible then begin
    LoadBlock16x8x8LibJPEG(Index,1);
    CodeBlock(1);
    LoadBlock16x8x8LibJPEG(Index,2);
    CodeBlock(2);
   end else begin
    LoadBlock16x8x8(Index,1);
    CodeBlock(1);
    LoadBlock16x8x8(Index,2);
    CodeBlock(2);
   end;
  end;
 end else if (fComponentHorizontalSamples[0]=2) and (fComponentVerticalSamples[0]=2) then begin
  for Index:=0 to fMCUsPerRow-1 do begin
   LoadBlock8x8(Index*2,0,0);
   CodeBlock(0);
   LoadBlock8x8((Index*2)+1,0,0);
   CodeBlock(0);
   LoadBlock8x8(Index*2,1,0);
   CodeBlock(0);
   LoadBlock8x8((Index*2)+1,1,0);
   CodeBlock(0);
   if fLibJPEGCompatible then begin
    LoadBlock16x8LibJPEG(Index,1);
    CodeBlock(1);
    LoadBlock16x8LibJPEG(Index,2);
    CodeBlock(2);
   end else begin
    LoadBlock16x8(Index,1);
    CodeBlock(1);
    LoadBlock16x8(Index,2);
    CodeBlock(2);
   end;
  end;
 end;
end;

// Converts one row of pixels into the sample rows of the MCU row and codes the MCU row once it is complete
procedure TPasLLMJPEGEncoder.LoadMCU(const aScanline:TPasLLMPointer);
var Row:PPasLLMUInt8Array;
    ComponentIndex:TPasLLMInt32;
    RowOffset:TPasLLMSizeInt;
begin

 // Color conversion into the current sample row
 RowOffset:=TPasLLMSizeInt(fMCUYOffset)*fImageWidthMCU;
 if fCountComponents=1 then begin
  ConvertRGBAToY(@fMCUChannels[RowOffset],aScanline,fImageWidth);
 end else begin
  ConvertRGBAToYCbCr(@fMCUChannels[RowOffset],
                     @fMCUChannels[fMCUChannelSize+RowOffset],
                     @fMCUChannels[(fMCUChannelSize*2)+RowOffset],
                     aScanline,
                     fImageWidth);
 end;

 // Repeat the last sample of the row up to the width of the MCUs
 if fImageWidth<fImageWidthMCU then begin
  for ComponentIndex:=0 to fCountComponents-1 do begin
   Row:=@fMCUChannels[(fMCUChannelSize*ComponentIndex)+RowOffset];
   FillChar(Row^[fImageWidth],fImageWidthMCU-fImageWidth,Row^[fImageWidth-1]);
  end;
 end;

 // Code the MCU row once all its rows are present
 inc(fMCUYOffset);
 if fMCUYOffset=fMCUHeight then begin
  ProcessMCURow;
  fMCUYOffset:=0;
 end;

end;

// Sorts the symbols by frequency with a stable byte-wise radix sort; the result is one of the two arrays
function TPasLLMJPEGEncoder.RadixSortSymbols(const aCountSymbols:TPasLLMUInt32;const aSymbolsA,aSymbolsB:PPasLLMJPEGHuffmanSymbolFrequencies):PPasLLMJPEGHuffmanSymbolFrequencies;
const MaximumPasses=4;
var Index,Frequency,TotalPasses,CurrentOffset,Key:TPasLLMUInt32;
    PassShift,Pass:TPasLLMInt32;
    CurrentSymbols,NewSymbols,Swap:PPasLLMJPEGHuffmanSymbolFrequencies;
    Histogram:array[0..(256*MaximumPasses)-1] of TPasLLMUInt32;
    Offsets:array[0..255] of TPasLLMUInt32;
begin

 // Histograms of the four bytes of the frequencies
 FillChar(Histogram,SizeOf(Histogram),#0);
 for Index:=0 to aCountSymbols-1 do begin
  Frequency:=aSymbolsA^[Index].Key;
  inc(Histogram[Frequency and $ff]);
  inc(Histogram[256+((Frequency shr 8) and $ff)]);
  inc(Histogram[512+((Frequency shr 16) and $ff)]);
  inc(Histogram[768+((Frequency shr 24) and $ff)]);
 end;

 // Skip the upper bytes that are zero for all symbols
 CurrentSymbols:=aSymbolsA;
 NewSymbols:=aSymbolsB;
 TotalPasses:=MaximumPasses;
 while (TotalPasses>1) and (aCountSymbols=Histogram[(TotalPasses-1)*256]) do begin
  dec(TotalPasses);
 end;

 // One counting sort per byte
 PassShift:=0;
 for Pass:=0 to TPasLLMInt32(TotalPasses)-1 do begin

  CurrentOffset:=0;
  for Index:=0 to 255 do begin
   Offsets[Index]:=CurrentOffset;
   inc(CurrentOffset,Histogram[(Pass shl 8)+TPasLLMInt32(Index)]);
  end;

  for Index:=0 to aCountSymbols-1 do begin
   Key:=(CurrentSymbols^[Index].Key shr PassShift) and $ff;
   NewSymbols^[Offsets[Key]]:=CurrentSymbols^[Index];
   inc(Offsets[Key]);
  end;

  Swap:=CurrentSymbols;
  CurrentSymbols:=NewSymbols;
  NewSymbols:=Swap;
  inc(PassShift,8);

 end;

 result:=CurrentSymbols;

end;

// Replaces the sorted frequencies by the code lengths of a minimum-redundancy code, in place (after Moffat and
// Katajainen)
procedure TPasLLMJPEGEncoder.CalculateMinimumRedundancy(const aSymbols:PPasLLMJPEGHuffmanSymbolFrequencies;const aCount:TPasLLMInt32);
var Root,Leaf,Next,Available,Used,Depth:TPasLLMInt32;
begin

 // Trivial cases
 if aCount=0 then begin
  exit;
 end else if aCount=1 then begin
  aSymbols^[0].Key:=1;
  exit;
 end;

 // Build the tree, keeping parent pointers in the keys
 inc(aSymbols^[0].Key,aSymbols^[1].Key);
 Root:=0;
 Leaf:=2;
 for Next:=1 to aCount-2 do begin

  if (Leaf>=aCount) or (aSymbols^[Root].Key<aSymbols^[Leaf].Key) then begin
   aSymbols^[Next].Key:=aSymbols^[Root].Key;
   aSymbols^[Root].Key:=Next;
   inc(Root);
  end else begin
   aSymbols^[Next].Key:=aSymbols^[Leaf].Key;
   inc(Leaf);
  end;

  if (Leaf>=aCount) or ((Root<Next) and (aSymbols^[Root].Key<aSymbols^[Leaf].Key)) then begin
   inc(aSymbols^[Next].Key,aSymbols^[Root].Key);
   aSymbols^[Root].Key:=Next;
   inc(Root);
  end else begin
   inc(aSymbols^[Next].Key,aSymbols^[Leaf].Key);
   inc(Leaf);
  end;

 end;

 // Depths of the internal nodes
 aSymbols^[aCount-2].Key:=0;
 for Next:=aCount-3 downto 0 do begin
  aSymbols^[Next].Key:=aSymbols^[aSymbols^[Next].Key].Key+1;
 end;

 // Depths of the leaves
 Available:=1;
 Used:=0;
 Depth:=0;
 Root:=aCount-2;
 Next:=aCount-1;
 while Available>0 do begin

  while (Root>=0) and (TPasLLMUInt32(aSymbols^[Root].Key)=TPasLLMUInt32(Depth)) do begin
   inc(Used);
   dec(Root);
  end;

  while Available>Used do begin
   aSymbols^[Next].Key:=Depth;
   dec(Next);
   dec(Available);
  end;

  Available:=2*Used;
  inc(Depth);
  Used:=0;

 end;

end;

// Moves codes longer than the limit to shorter lengths while keeping the code complete
procedure TPasLLMJPEGEncoder.HuffmanEnforceMaxCodeSize(var aCountCodes:TPasLLMJPEGHuffmanCodeSizeCounts;const aCodeListLength,aMaxCodeSize:TPasLLMInt32);
var Index:TPasLLMInt32;
    Total:TPasLLMUInt32;
begin

 if aCodeListLength<=1 then begin
  exit;
 end;

 // Fold the overlong codes into the maximum length
 for Index:=aMaxCodeSize+1 to PasLLMJPEGMaximumHuffmanCodeSize do begin
  inc(aCountCodes[aMaxCodeSize],aCountCodes[Index]);
 end;

 // Kraft sum in units of the longest code
 Total:=0;
 for Index:=aMaxCodeSize downto 1 do begin
  inc(Total,TPasLLMUInt32(aCountCodes[Index]) shl (aMaxCodeSize-Index));
 end;

 // Lengthen shorter codes until the sum fits
 while Total<>(TPasLLMUInt32(1) shl aMaxCodeSize) do begin
  dec(aCountCodes[aMaxCodeSize]);
  for Index:=aMaxCodeSize-1 downto 1 do begin
   if aCountCodes[Index]<>0 then begin
    dec(aCountCodes[Index]);
    inc(aCountCodes[Index+1],2);
    break;
   end;
  end;
  dec(Total);
 end;

end;

// Builds a Huffman table from the counted symbol frequencies; a reserved symbol keeps the all-ones code unused
procedure TPasLLMJPEGEncoder.OptimizeHuffmanTable(const aTableIndex,aTableLength:TPasLLMInt32);
const CodeSizeLimit=16;
var CountUsedSymbols,Index:TPasLLMInt32;
    SymbolFrequencies:PPasLLMJPEGHuffmanSymbolFrequencies;
    SymbolsA,SymbolsB:TPasLLMJPEGHuffmanSymbolFrequencies;
    CountCodes:TPasLLMJPEGHuffmanCodeSizeCounts;
begin

 // Reserved symbol plus all used symbols
 SymbolsA[0].Key:=1;
 SymbolsA[0].Index:=0;
 CountUsedSymbols:=1;
 for Index:=1 to aTableLength do begin
  if fHuffmanCounts[aTableIndex,Index-1]>0 then begin
   SymbolsA[CountUsedSymbols].Key:=fHuffmanCounts[aTableIndex,Index-1];
   SymbolsA[CountUsedSymbols].Index:=Index;
   inc(CountUsedSymbols);
  end;
 end;

 // Code lengths
 SymbolFrequencies:=RadixSortSymbols(CountUsedSymbols,@SymbolsA,@SymbolsB);
 CalculateMinimumRedundancy(SymbolFrequencies,CountUsedSymbols);
 FillChar(CountCodes,SizeOf(CountCodes),#0);
 for Index:=0 to CountUsedSymbols-1 do begin
  inc(CountCodes[SymbolFrequencies^[Index].Key]);
 end;
 HuffmanEnforceMaxCodeSize(CountCodes,CountUsedSymbols,CodeSizeLimit);

 // Code counts per length without the code of the reserved symbol
 FillChar(fHuffmanBits[aTableIndex],SizeOf(fHuffmanBits[aTableIndex]),#0);
 for Index:=1 to CodeSizeLimit do begin
  fHuffmanBits[aTableIndex,Index]:=CountCodes[Index];
 end;
 for Index:=CodeSizeLimit downto 1 do begin
  if fHuffmanBits[aTableIndex,Index]<>0 then begin
   dec(fHuffmanBits[aTableIndex,Index]);
   break;
  end;
 end;

 // Symbols from the most to the least frequent
 for Index:=CountUsedSymbols-1 downto 1 do begin
  fHuffmanValues[aTableIndex,CountUsedSymbols-(Index+1)]:=SymbolFrequencies^[Index].Index-1;
 end;

end;

// Builds the optimized Huffman tables from the counts of the first pass and starts the second pass
function TPasLLMJPEGEncoder.TerminatePassOne:boolean;
begin
 OptimizeHuffmanTable(0,PasLLMJPEGDCCodeCount);
 OptimizeHuffmanTable(2,PasLLMJPEGACCodeCount);
 if fCountComponents>1 then begin
  OptimizeHuffmanTable(1,PasLLMJPEGDCCodeCount);
  OptimizeHuffmanTable(3,PasLLMJPEGACCodeCount);
 end;
 result:=InitSecondPass;
end;

// Pads the last byte with one bits and writes the end of image marker
function TPasLLMJPEGEncoder.TerminatePassTwo:boolean;
const MarkerEOI=$d9;
begin
 PutBits($7f,7);
 EmitMarker(MarkerEOI);
 inc(fPassIndex);
 result:=true;
end;

// Completes the last MCU row by repeating its last sample row and ends the pass
function TPasLLMJPEGEncoder.ProcessEndOfImage:boolean;
var ComponentIndex,RowIndex:TPasLLMInt32;
begin

 if fMCUYOffset<>0 then begin

  // Repeat the last sample row
  for ComponentIndex:=0 to fCountComponents-1 do begin
   for RowIndex:=fMCUYOffset to fMCUHeight-1 do begin
    Move(fMCUChannels[(fMCUChannelSize*ComponentIndex)+(TPasLLMSizeInt(fMCUYOffset-1)*fImageWidthMCU)],
         fMCUChannels[(fMCUChannelSize*ComponentIndex)+(TPasLLMSizeInt(RowIndex)*fImageWidthMCU)],
         fImageWidthMCU);
   end;
  end;

  // libjpeg pads the rows of a 2:1 vertically downsampled group with the last row and repeats the last averaged
  // chroma row below that
  if fLibJPEGCompatible and (fMCUHeight=16) then begin
   fChromaValidRows:=(fMCUYOffset+1) shr 1;
  end;
  ProcessMCURow;
  fChromaValidRows:=8;

 end;

 if fPassIndex=1 then begin
  result:=TerminatePassOne;
 end else begin
  result:=TerminatePassTwo;
 end;

end;

// Takes the next row of pixels, or ends the pass when the row is nil
function TPasLLMJPEGEncoder.ProcessScanline(const aScanline:TPasLLMPointer):boolean;
begin
 result:=false;
 if (fPassIndex<1) or (fPassIndex>2) then begin
  exit;
 end;
 if assigned(aScanline) then begin
  LoadMCU(aScanline);
 end else begin
  if not ProcessEndOfImage then begin
   exit;
  end;
 end;
 result:=true;
end;

// Encodes the RGBA8 frame; returns false for invalid dimensions
function TPasLLMJPEGEncoder.Encode(const aFrameData:TPasLLMPointer;const aWidth,aHeight,aQuality:TPasLLMInt32;out aCompressedData:TPasLLMUInt8DynamicArray;const aFast:boolean;const aChromaSubsampling:TPasLLMInt32):boolean;
var PassIndex,Passes,RowIndex:TPasLLMInt32;
    PixelIndex,PixelCount:TPasLLMSizeInt;
    Pixel:PPasLLMUInt8Array;
    OK,HasColor:boolean;
begin

 result:=false;
 aCompressedData:=nil;
 if (not assigned(aFrameData)) or (aWidth<1) or (aWidth>65535) or (aHeight<1) or (aHeight>65535) then begin
  exit;
 end;

 // Settings
 fCompressedData:=nil;
 fCompressedDataPosition:=0;
 if aQuality<1 then begin
  fQuality:=1;
 end else if aQuality>100 then begin
  fQuality:=100;
 end else begin
  fQuality:=aQuality;
 end;
 fTwoPass:=not aFast;
 fPassIndex:=0;
 fChromaValidRows:=8;

 // Chroma subsampling
 case aChromaSubsampling of
  0:begin
   fBlockEncodingMode:=1;
  end;
  1:begin
   fBlockEncodingMode:=2;
  end;
  2:begin
   fBlockEncodingMode:=3;
  end;
  else begin
   if fLibJPEGCompatible then begin
    fBlockEncodingMode:=3;
   end else if fQuality>=95 then begin
    fBlockEncodingMode:=1;
   end else if fQuality>=50 then begin
    fBlockEncodingMode:=2;
   end else begin
    fBlockEncodingMode:=3;
   end;
  end;
 end;

 // Greyscale images get a single component, except in the libjpeg-compatible mode
 if (not aFast) and not fLibJPEGCompatible then begin
  HasColor:=false;
  PixelCount:=TPasLLMSizeInt(aWidth)*aHeight;
  for PixelIndex:=0 to PixelCount-1 do begin
   Pixel:=@PPasLLMUInt8Array(aFrameData)^[PixelIndex*4];
   if (Pixel^[0]<>Pixel^[1]) or (Pixel^[0]<>Pixel^[2]) then begin
    HasColor:=true;
    break;
   end;
  end;
  if not HasColor then begin
   fBlockEncodingMode:=0;
  end;
 end;

 try

  // One or two passes over all rows
  if Setup(aWidth,aHeight) then begin
   OK:=true;
   if fTwoPass then begin
    Passes:=2;
   end else begin
    Passes:=1;
   end;
   for PassIndex:=0 to Passes-1 do begin
    for RowIndex:=0 to aHeight-1 do begin
     OK:=ProcessScanline(@PPasLLMUInt8Array(aFrameData)^[(TPasLLMSizeInt(RowIndex)*aWidth)*4]);
     if not OK then begin
      break;
     end;
    end;
    if OK then begin
     OK:=ProcessScanline(nil);
    end;
    if not OK then begin
     break;
    end;
   end;
   if OK then begin
    SetLength(fCompressedData,fCompressedDataPosition);
    aCompressedData:=fCompressedData;
    result:=true;
   end;
  end;

 finally
  fCompressedData:=nil;
 end;

end;

{ TPasLLMJPEGDecoder }

constructor TPasLLMJPEGDecoder.Create;
var Index,Value:TPasLLMInt32;
begin
 inherited Create;

 // Range limit of the inverse DCT output: values centered on zero wrap with a mask of 1023 into 128..255 for
 // 0..127, 255 above, 0 below and 0..127 for -128..-1, like the table of libjpeg
 for Index:=0 to PasLLMJPEGRangeLimitSize-1 do begin
  if Index<128 then begin
   fRangeLimit[Index]:=Index+128;
  end else if Index<512 then begin
   fRangeLimit[Index]:=255;
  end else if Index<896 then begin
   fRangeLimit[Index]:=0;
  end else begin
   fRangeLimit[Index]:=Index-896;
  end;
 end;

 // YCbCr to RGB tables of libjpeg with 16 fractional bits
 for Index:=0 to 255 do begin
  Value:=Index-128;
  fCrToRed[Index]:=ShiftRight((91881*Value)+32768,16);
  fCbToBlue[Index]:=ShiftRight((116130*Value)+32768,16);
  fCrToGreen[Index]:=(-46802)*Value;
  fCbToGreen[Index]:=((-22554)*Value)+32768;
 end;

end;

destructor TPasLLMJPEGDecoder.Destroy;
var Index:TPasLLMInt32;
begin
 for Index:=0 to PasLLMJPEGDecoderComponentCount-1 do begin
  fComponents[Index].Coefficients:=nil;
  fComponents[Index].Samples:=nil;
  fComponents[Index].RowBuffer:=nil;
 end;
 inherited Destroy;
end;

// Aborts decoding of invalid or unsupported data
procedure TPasLLMJPEGDecoder.Fail;
begin
 raise EPasLLMJPEGDecoder.Create('Invalid or unsupported JPEG data');
end;

// Reads the length of the segment at the current position and checks that the segment lies inside the data
function TPasLLMJPEGDecoder.ReadSegmentLength:TPasLLMInt32;
begin
 if (fPosition+2)>fDataSize then begin
  Fail;
 end;
 result:=(TPasLLMInt32(fData^[fPosition]) shl 8) or fData^[fPosition+1];
 if (result<2) or ((fPosition+result)>fDataSize) then begin
  Fail;
 end;
end;

// A byte of the current segment at an offset from its length field
function TPasLLMJPEGDecoder.SegmentByte(const aOffset:TPasLLMSizeInt):TPasLLMInt32;
begin
 if (fPosition+aOffset)>=fDataSize then begin
  Fail;
 end;
 result:=fData^[fPosition+aOffset];
end;

// Refills the bit buffer to at least 25 bits from the entropy-coded data. A stuffed $ff $00 yields $ff; a marker
// stops the reading and, like the end of the data, yields zero bits that are counted as padding.
procedure TPasLLMJPEGDecoder.FillBitBuffer;
var Value,Next,Fill:TPasLLMInt32;
    Padding:boolean;
begin
 while fBitCount<=24 do begin

  // Next data byte, unless a marker or the end of the data has been reached
  Padding:=true;
  Value:=0;
  if (fUnreadMarker=0) and (fPosition<fDataSize) then begin
   Value:=fData^[fPosition];
   inc(fPosition);
   if Value=$ff then begin
    Next:=-1;
    while fPosition<fDataSize do begin
     Fill:=fData^[fPosition];
     inc(fPosition);
     if Fill<>$ff then begin
      Next:=Fill;
      break;
     end;
    end;
    if Next=0 then begin
     Padding:=false;
    end else begin
     if Next>0 then begin
      fUnreadMarker:=Next;
     end else begin
      fPosition:=fDataSize;
     end;
     Value:=0;
    end;
   end else begin
    Padding:=false;
   end;
  end;

  // Append the byte
  fBitBuffer:=(fBitBuffer shl 8) or TPasLLMUInt32(Value);
  inc(fBitCount,8);
  if Padding then begin
   inc(fPaddingBits,8);
  end;

 end;
end;

// Returns the next bits without consuming them, at most 16
function TPasLLMJPEGDecoder.PeekBits(const aCount:TPasLLMInt32):TPasLLMInt32;
begin
 if fBitCount<aCount then begin
  FillBitBuffer;
 end;
 result:=(fBitBuffer shr (fBitCount-aCount)) and ((TPasLLMUInt32(1) shl aCount)-1);
end;

// Consumes bits; consuming padding means the entropy-coded data ended too early
procedure TPasLLMJPEGDecoder.SkipBits(const aCount:TPasLLMInt32);
begin
 dec(fBitCount,aCount);
 if fBitCount<fPaddingBits then begin
  Fail;
 end;
end;

// Reads and consumes the next bits, at most 16
function TPasLLMJPEGDecoder.GetBits(const aCount:TPasLLMInt32):TPasLLMInt32;
begin
 if aCount=0 then begin
  result:=0;
 end else begin
  result:=PeekBits(aCount);
  SkipBits(aCount);
 end;
end;

// Reads a value of the given bit size and extends it to its signed value
function TPasLLMJPEGDecoder.ReceiveExtend(const aSize:TPasLLMInt32):TPasLLMInt32;
begin
 result:=GetBits(aSize);
 if result<(1 shl (aSize-1)) then begin
  result:=(result-(1 shl aSize))+1;
 end;
end;

// Decodes one Huffman symbol
function TPasLLMJPEGDecoder.DecodeHuffman(const aTable:PPasLLMJPEGHuffmanTable):TPasLLMInt32;
var LookAhead,Count,Code,CodeLength,Index:TPasLLMInt32;
begin

 // Short codes from the lookahead table
 LookAhead:=PeekBits(PasLLMJPEGLookAheadBits);
 Count:=aTable^.LookAheadBits[LookAhead];
 if Count<>0 then begin
  SkipBits(Count);
  result:=aTable^.LookAheadSymbols[LookAhead];
  exit;
 end;

 // Longer codes against the canonical code limits
 Code:=PeekBits(PasLLMJPEGHuffmanCodeLengthCount);
 CodeLength:=PasLLMJPEGLookAheadBits+1;
 while CodeLength<=PasLLMJPEGHuffmanCodeLengthCount do begin
  Index:=Code shr (PasLLMJPEGHuffmanCodeLengthCount-CodeLength);
  if Index<=aTable^.MaximumCode[CodeLength] then begin
   SkipBits(CodeLength);
   Index:=aTable^.ValueOffset[CodeLength]+Index;
   if (Index<0) or (Index>=PasLLMJPEGHuffmanSymbolCount) then begin
    Fail;
   end;
   result:=aTable^.Values[Index];
   exit;
  end;
  inc(CodeLength);
 end;

 // No code matched
 Fail;
 result:=0;

end;

// Skips to the next marker at the current position and returns its code, or 0 at the end of the data
function TPasLLMJPEGDecoder.FindMarker:TPasLLMInt32;
var Value:TPasLLMInt32;
begin
 result:=0;
 while fPosition<fDataSize do begin
  Value:=fData^[fPosition];
  inc(fPosition);
  if Value=$ff then begin
   while (fPosition<fDataSize) and (fData^[fPosition]=$ff) do begin
    inc(fPosition);
   end;
   if fPosition>=fDataSize then begin
    break;
   end;
   Value:=fData^[fPosition];
   inc(fPosition);
   if Value<>0 then begin
    result:=Value;
    exit;
   end;
  end;
 end;
end;

// The marker the entropy-coded data stopped at, or the next marker in the data
function TPasLLMJPEGDecoder.NextMarker:TPasLLMInt32;
begin
 if fUnreadMarker<>0 then begin
  result:=fUnreadMarker;
  fUnreadMarker:=0;
 end else begin
  result:=FindMarker;
 end;
end;

// Builds the decoding tables of a Huffman table from its code counts per length and its symbols like libjpeg
procedure TPasLLMJPEGDecoder.BuildHuffmanTable(const aTable:PPasLLMJPEGHuffmanTable;const aCounts,aValues:array of TPasLLMUInt8);
var CodeLength,Index,Position,Count,CurrentSize,LookBits,Fill:TPasLLMInt32;
    Code:TPasLLMInt64;
    HuffmanSizes:array[0..PasLLMJPEGHuffmanSymbolCount] of TPasLLMUInt8;
    HuffmanCodes:array[0..PasLLMJPEGHuffmanSymbolCount] of TPasLLMUInt32;
begin

 // Code length of every code
 FillChar(HuffmanCodes,SizeOf(HuffmanCodes),#0);
 Position:=0;
 for CodeLength:=1 to PasLLMJPEGHuffmanCodeLengthCount do begin
  Count:=aCounts[CodeLength];
  if (Position+Count)>PasLLMJPEGHuffmanSymbolCount then begin
   Fail;
  end;
  for Index:=1 to Count do begin
   HuffmanSizes[Position]:=CodeLength;
   inc(Position);
  end;
 end;
 HuffmanSizes[Position]:=0;
 Count:=Position;
 if Count>length(aValues) then begin
  Fail;
 end;

 // Canonical codes; a code must not reach the all-ones code of its length
 Code:=0;
 CurrentSize:=HuffmanSizes[0];
 Position:=0;
 while HuffmanSizes[Position]<>0 do begin
  while HuffmanSizes[Position]=CurrentSize do begin
   HuffmanCodes[Position]:=Code;
   inc(Position);
   inc(Code);
  end;
  if Code>=(TPasLLMInt64(1) shl CurrentSize) then begin
   Fail;
  end;
  Code:=Code shl 1;
  inc(CurrentSize);
 end;

 // Code limits and value offsets per length
 Position:=0;
 for CodeLength:=1 to PasLLMJPEGHuffmanCodeLengthCount do begin
  if aCounts[CodeLength]<>0 then begin
   aTable^.ValueOffset[CodeLength]:=Position-TPasLLMInt32(HuffmanCodes[Position]);
   inc(Position,aCounts[CodeLength]);
   aTable^.MaximumCode[CodeLength]:=HuffmanCodes[Position-1];
  end else begin
   aTable^.ValueOffset[CodeLength]:=0;
   aTable^.MaximumCode[CodeLength]:=-1;
  end;
 end;
 aTable^.MaximumCode[0]:=-1;
 aTable^.MaximumCode[PasLLMJPEGHuffmanCodeLengthCount+1]:=$fffff;

 // Symbols and their largest value
 FillChar(aTable^.Values,SizeOf(aTable^.Values),#0);
 aTable^.MaximumValue:=0;
 for Index:=0 to Count-1 do begin
  aTable^.Values[Index]:=aValues[Index];
  if aTable^.MaximumValue<aValues[Index] then begin
   aTable^.MaximumValue:=aValues[Index];
  end;
 end;

 // Lookahead table for the codes up to nine bits
 FillChar(aTable^.LookAheadBits,SizeOf(aTable^.LookAheadBits),#0);
 FillChar(aTable^.LookAheadSymbols,SizeOf(aTable^.LookAheadSymbols),#0);
 Position:=0;
 for CodeLength:=1 to PasLLMJPEGLookAheadBits do begin
  for Index:=1 to aCounts[CodeLength] do begin
   LookBits:=TPasLLMInt32(HuffmanCodes[Position]) shl (PasLLMJPEGLookAheadBits-CodeLength);
   for Fill:=1 to 1 shl (PasLLMJPEGLookAheadBits-CodeLength) do begin
    aTable^.LookAheadBits[LookBits]:=CodeLength;
    aTable^.LookAheadSymbols[LookBits]:=aValues[Position];
    inc(LookBits);
   end;
   inc(Position);
  end;
 end;

 aTable^.Defined:=true;

end;

// Reads a SOF0, SOF1 or SOF2 frame header and prepares the components
procedure TPasLLMJPEGDecoder.ReadFrame(const aProgressive:boolean);
var SegmentLength,ComponentIndex,Offset:TPasLLMInt32;
    Component:PPasLLMJPEGDecoderComponent;
    Blocks,DataBound:TPasLLMInt64;
begin

 // Header
 if fFrameSeen then begin
  Fail;
 end;
 SegmentLength:=ReadSegmentLength;
 if SegmentLength<8 then begin
  Fail;
 end;
 if SegmentByte(2)<>8 then begin
  Fail;
 end;
 fHeight:=(SegmentByte(3) shl 8) or SegmentByte(4);
 fWidth:=(SegmentByte(5) shl 8) or SegmentByte(6);
 fCountComponents:=SegmentByte(7);
 if (fWidth=0) or (fHeight=0) or ((fCountComponents<>1) and (fCountComponents<>3)) or
    (SegmentLength<>(8+(3*fCountComponents))) then begin
  Fail;
 end;
 fProgressive:=aProgressive;

 // Components and their sampling factors
 fMaximumHorizontalSampling:=1;
 fMaximumVerticalSampling:=1;
 for ComponentIndex:=0 to fCountComponents-1 do begin
  Offset:=8+(ComponentIndex*3);
  Component:=@fComponents[ComponentIndex];
  Component^.ID:=SegmentByte(Offset);
  Component^.HorizontalSampling:=SegmentByte(Offset+1) shr 4;
  Component^.VerticalSampling:=SegmentByte(Offset+1) and 15;
  Component^.QuantizationTableIndex:=SegmentByte(Offset+2);
  Component^.QuantizationLatched:=false;
  if (Component^.HorizontalSampling<1) or (Component^.HorizontalSampling>4) or
     (Component^.VerticalSampling<1) or (Component^.VerticalSampling>4) or
     (Component^.QuantizationTableIndex>3) then begin
   Fail;
  end;
  if fMaximumHorizontalSampling<Component^.HorizontalSampling then begin
   fMaximumHorizontalSampling:=Component^.HorizontalSampling;
  end;
  if fMaximumVerticalSampling<Component^.VerticalSampling then begin
   fMaximumVerticalSampling:=Component^.VerticalSampling;
  end;
 end;

 // Frame geometry in MCUs
 fMCUsPerLine:=(fWidth+((8*fMaximumHorizontalSampling)-1)) div (8*fMaximumHorizontalSampling);
 fMCUsPerColumn:=(fHeight+((8*fMaximumVerticalSampling)-1)) div (8*fMaximumVerticalSampling);

 // Component geometry: downsampled size, blocks inside it and blocks padded to whole MCUs
 Blocks:=0;
 for ComponentIndex:=0 to fCountComponents-1 do begin
  Component:=@fComponents[ComponentIndex];
  Component^.Width:=((fWidth*Component^.HorizontalSampling)+(fMaximumHorizontalSampling-1)) div fMaximumHorizontalSampling;
  Component^.Height:=((fHeight*Component^.VerticalSampling)+(fMaximumVerticalSampling-1)) div fMaximumVerticalSampling;
  Component^.WidthInBlocks:=(Component^.Width+7) shr 3;
  Component^.HeightInBlocks:=(Component^.Height+7) shr 3;
  Component^.BlocksPerLine:=fMCUsPerLine*Component^.HorizontalSampling;
  Component^.BlocksPerColumn:=fMCUsPerColumn*Component^.VerticalSampling;
  inc(Blocks,TPasLLMInt64(Component^.WidthInBlocks)*Component^.HeightInBlocks);
 end;

 // Every block costs at least one bit of entropy-coded data, which bounds the memory a frame may claim
 DataBound:=(TPasLLMInt64(fDataSize)*8)+1024;
 if (Blocks>DataBound) or ((TPasLLMInt64(fWidth)*fHeight)>(high(TPasLLMSizeInt) div 8)) then begin
  Fail;
 end;

 inc(fPosition,SegmentLength);
 fFrameSeen:=true;

end;

// Reads one or more Huffman tables
procedure TPasLLMJPEGDecoder.ReadHuffmanTables;
var SegmentLength,Offset,Value,TableClass,TableIndex,CodeLength,Count,Index:TPasLLMInt32;
    Counts:array[0..PasLLMJPEGHuffmanCodeLengthCount] of TPasLLMUInt8;
    Values:array[0..PasLLMJPEGHuffmanSymbolCount-1] of TPasLLMUInt8;
begin
 FillChar(Values,SizeOf(Values),#0);
 SegmentLength:=ReadSegmentLength;
 Offset:=2;
 while Offset<SegmentLength do begin

  // Class and destination
  Value:=SegmentByte(Offset);
  TableClass:=Value shr 4;
  TableIndex:=Value and 15;
  if (TableClass>1) or (TableIndex>3) or ((Offset+17)>SegmentLength) then begin
   Fail;
  end;

  // Code counts per length
  Counts[0]:=0;
  Count:=0;
  for CodeLength:=1 to PasLLMJPEGHuffmanCodeLengthCount do begin
   Counts[CodeLength]:=SegmentByte(Offset+CodeLength);
   inc(Count,Counts[CodeLength]);
  end;
  inc(Offset,17);
  if (Count>PasLLMJPEGHuffmanSymbolCount) or ((Offset+Count)>SegmentLength) then begin
   Fail;
  end;

  // Symbols
  for Index:=0 to Count-1 do begin
   Values[Index]:=SegmentByte(Offset+Index);
  end;
  inc(Offset,Count);
  BuildHuffmanTable(@fHuffmanTables[(TableClass*4)+TableIndex],Counts,Slice(Values,Count));

 end;
 inc(fPosition,SegmentLength);
end;

// Reads one or more quantization tables with 8- or 16-bit entries, stored in natural order
procedure TPasLLMJPEGDecoder.ReadQuantizationTables;
var SegmentLength,Offset,Value,Precision,TableIndex,Index:TPasLLMInt32;
begin
 SegmentLength:=ReadSegmentLength;
 Offset:=2;
 while Offset<SegmentLength do begin

  Value:=SegmentByte(Offset);
  Precision:=Value shr 4;
  TableIndex:=Value and 15;
  inc(Offset);
  if (Precision>1) or (TableIndex>3) or ((Offset+(64*(Precision+1)))>SegmentLength) then begin
   Fail;
  end;

  for Index:=0 to PasLLMJPEGBlockSize-1 do begin
   if Precision<>0 then begin
    Value:=(SegmentByte(Offset) shl 8) or SegmentByte(Offset+1);
    inc(Offset,2);
   end else begin
    Value:=SegmentByte(Offset);
    inc(Offset);
   end;
   fQuantizationTables[TableIndex,PasLLMJPEGNaturalOrder[Index]]:=TPasLLMInt16(Value);
  end;
  fQuantizationDefined[TableIndex]:=true;

 end;
 inc(fPosition,SegmentLength);
end;

// Reads the number of MCUs between restart markers
procedure TPasLLMJPEGDecoder.ReadRestartInterval;
var SegmentLength:TPasLLMInt32;
begin
 SegmentLength:=ReadSegmentLength;
 if SegmentLength<>4 then begin
  Fail;
 end;
 fRestartInterval:=(SegmentByte(2) shl 8) or SegmentByte(3);
 inc(fPosition,SegmentLength);
end;

// Notes a JFIF APP0 segment, which marks three components as YCbCr
procedure TPasLLMJPEGDecoder.ReadApplication0;
var SegmentLength:TPasLLMInt32;
begin
 SegmentLength:=ReadSegmentLength;
 if (SegmentLength>=16) and
    (SegmentByte(2)=$4a) and
    (SegmentByte(3)=$46) and
    (SegmentByte(4)=$49) and
    (SegmentByte(5)=$46) and
    (SegmentByte(6)=0) then begin
  fSawJFIF:=true;
 end;
 inc(fPosition,SegmentLength);
end;

// Notes an Adobe APP14 segment and its color transform
procedure TPasLLMJPEGDecoder.ReadApplication14;
var SegmentLength:TPasLLMInt32;
begin
 SegmentLength:=ReadSegmentLength;
 if (SegmentLength>=14) and
    (SegmentByte(2)=$41) and
    (SegmentByte(3)=$64) and
    (SegmentByte(4)=$6f) and
    (SegmentByte(5)=$62) and
    (SegmentByte(6)=$65) then begin
  fSawAdobe:=true;
  fAdobeTransform:=SegmentByte(13);
 end;
 inc(fPosition,SegmentLength);
end;

// Skips a segment the decoder does not need
procedure TPasLLMJPEGDecoder.SkipSegment;
begin
 inc(fPosition,ReadSegmentLength);
end;

// Checks a Huffman table a scan uses; missing tables 0 and 1 are the standard tables like in libjpeg
procedure TPasLLMJPEGDecoder.EnsureHuffmanTable(const aIndex:TPasLLMInt32;const aDC:boolean);
var Table:PPasLLMJPEGHuffmanTable;
begin
 if aDC then begin
  Table:=@fHuffmanTables[aIndex];
 end else begin
  Table:=@fHuffmanTables[4+aIndex];
 end;
 if not Table^.Defined then begin
  case aIndex of
   0:begin
    if aDC then begin
     BuildHuffmanTable(Table,PasLLMJPEGStandardDCLuminanceBits,PasLLMJPEGStandardDCLuminanceValues);
    end else begin
     BuildHuffmanTable(Table,PasLLMJPEGStandardACLuminanceBits,PasLLMJPEGStandardACLuminanceValues);
    end;
   end;
   1:begin
    if aDC then begin
     BuildHuffmanTable(Table,PasLLMJPEGStandardDCChrominanceBits,PasLLMJPEGStandardDCChrominanceValues);
    end else begin
     BuildHuffmanTable(Table,PasLLMJPEGStandardACChrominanceBits,PasLLMJPEGStandardACChrominanceValues);
    end;
   end;
   else begin
    Fail;
   end;
  end;
 end;
 if aDC and (Table^.MaximumValue>15) then begin
  Fail;
 end;
end;

// Reads a scan header, latches the quantization tables of its components and decodes its data
procedure TPasLLMJPEGDecoder.ReadScan;
var SegmentLength,Index,ComponentIndex,Value,ComponentID,BlocksInMCU:TPasLLMInt32;
    Component:PPasLLMJPEGDecoderComponent;
begin

 // Components of the scan and their tables
 if not fFrameSeen then begin
  Fail;
 end;
 SegmentLength:=ReadSegmentLength;
 fScanCountComponents:=SegmentByte(2);
 if (fScanCountComponents<1) or (fScanCountComponents>fCountComponents) or
    (SegmentLength<>(6+(2*fScanCountComponents))) then begin
  Fail;
 end;
 BlocksInMCU:=0;
 for Index:=0 to fScanCountComponents-1 do begin
  ComponentID:=SegmentByte(3+(Index*2));
  Value:=SegmentByte(4+(Index*2));
  fScanComponents[Index]:=-1;
  for ComponentIndex:=0 to fCountComponents-1 do begin
   if fComponents[ComponentIndex].ID=ComponentID then begin
    fScanComponents[Index]:=ComponentIndex;
    break;
   end;
  end;
  if fScanComponents[Index]<0 then begin
   Fail;
  end;
  for ComponentIndex:=0 to Index-1 do begin
   if fScanComponents[ComponentIndex]=fScanComponents[Index] then begin
    Fail;
   end;
  end;
  Component:=@fComponents[fScanComponents[Index]];
  Component^.DCTableIndex:=Value shr 4;
  Component^.ACTableIndex:=Value and 15;
  if (Component^.DCTableIndex>3) or (Component^.ACTableIndex>3) then begin
   Fail;
  end;
  inc(BlocksInMCU,Component^.HorizontalSampling*Component^.VerticalSampling);
 end;
 if (fScanCountComponents>1) and (BlocksInMCU>10) then begin
  Fail;
 end;

 // Spectral selection and successive approximation
 fSpectralStart:=SegmentByte(3+(fScanCountComponents*2));
 fSpectralEnd:=SegmentByte(4+(fScanCountComponents*2));
 Value:=SegmentByte(5+(fScanCountComponents*2));
 fApproximationHigh:=Value shr 4;
 fApproximationLow:=Value and 15;
 if fProgressive then begin
  if fSpectralStart=0 then begin
   if fSpectralEnd<>0 then begin
    Fail;
   end;
  end else begin
   if (fSpectralEnd<fSpectralStart) or (fSpectralEnd>63) or (fScanCountComponents<>1) then begin
    Fail;
   end;
  end;
  if (fApproximationHigh>13) or (fApproximationLow>13) then begin
   Fail;
  end;
 end else begin
  fSpectralStart:=0;
  fSpectralEnd:=63;
  fApproximationHigh:=0;
  fApproximationLow:=0;
 end;
 inc(fPosition,SegmentLength);

 // Tables the scan needs; quantization tables are latched when a component first appears
 for Index:=0 to fScanCountComponents-1 do begin
  Component:=@fComponents[fScanComponents[Index]];
  if (not fProgressive) or ((fSpectralStart=0) and (fApproximationHigh=0)) then begin
   EnsureHuffmanTable(Component^.DCTableIndex,true);
  end;
  if (not fProgressive) or (fSpectralStart>0) then begin
   EnsureHuffmanTable(Component^.ACTableIndex,false);
  end;
  if not Component^.QuantizationLatched then begin
   if not fQuantizationDefined[Component^.QuantizationTableIndex] then begin
    Fail;
   end;
   Component^.QuantizationTable:=fQuantizationTables[Component^.QuantizationTableIndex];
   Component^.QuantizationLatched:=true;
  end;
  if length(Component^.Coefficients)=0 then begin
   SetLength(Component^.Coefficients,(TPasLLMSizeInt(Component^.BlocksPerLine)*Component^.BlocksPerColumn)*PasLLMJPEGBlockSize);
  end;
 end;

 DecodeScan;
 inc(fScansDecoded);

end;

// Handles a restart marker between restart intervals: the remaining bits are dropped, the predictors and the
// end-of-band run start over
procedure TPasLLMJPEGDecoder.ProcessRestart;
var Marker,Index:TPasLLMInt32;
begin
 fBitBuffer:=0;
 fBitCount:=0;
 fPaddingBits:=0;
 Marker:=NextMarker;
 if (Marker<$d0) or (Marker>$d7) then begin
  fUnreadMarker:=Marker;
 end;
 for Index:=0 to fScanCountComponents-1 do begin
  fComponents[fScanComponents[Index]].DCPredictor:=0;
 end;
 fEndOfBandRun:=0;
end;

// Decodes one block of a component in the mode of the current scan
procedure TPasLLMJPEGDecoder.DecodeBlock(const aComponent:PPasLLMJPEGDecoderComponent;const aBlockRow,aBlockColumn:TPasLLMInt32);
var Block:PPasLLMJPEGBlockWords;
begin
 Block:=@aComponent^.Coefficients[((TPasLLMSizeInt(aBlockRow)*aComponent^.BlocksPerLine)+aBlockColumn)*PasLLMJPEGBlockSize];
 if not fProgressive then begin
  DecodeBlockSequential(aComponent,Block);
 end else if fSpectralStart=0 then begin
  if fApproximationHigh=0 then begin
   DecodeBlockDCFirst(aComponent,Block);
  end else begin
   DecodeBlockDCRefine(Block);
  end;
 end else begin
  if fApproximationHigh=0 then begin
   DecodeBlockACFirst(aComponent,Block);
  end else begin
   DecodeBlockACRefine(aComponent,Block);
  end;
 end;
end;

// Sequential mode: DC difference and all AC coefficients
procedure TPasLLMJPEGDecoder.DecodeBlockSequential(const aComponent:PPasLLMJPEGDecoderComponent;const aBlock:PPasLLMJPEGBlockWords);
var Symbol,Index,Run,Size:TPasLLMInt32;
    ACTable:PPasLLMJPEGHuffmanTable;
begin

 // DC coefficient
 Symbol:=DecodeHuffman(@fHuffmanTables[aComponent^.DCTableIndex]);
 if Symbol<>0 then begin
  inc(aComponent^.DCPredictor,ReceiveExtend(Symbol));
 end;
 aBlock^[0]:=TPasLLMInt16(aComponent^.DCPredictor);

 // AC coefficients
 ACTable:=@fHuffmanTables[4+aComponent^.ACTableIndex];
 Index:=1;
 while Index<PasLLMJPEGBlockSize do begin
  Symbol:=DecodeHuffman(ACTable);
  Run:=Symbol shr 4;
  Size:=Symbol and 15;
  if Size<>0 then begin
   inc(Index,Run);
   aBlock^[PasLLMJPEGNaturalOrder[Index]]:=TPasLLMInt16(ReceiveExtend(Size));
  end else begin
   if Run<>15 then begin
    break;
   end;
   inc(Index,15);
  end;
  inc(Index);
 end;

end;

// Progressive DC scan, first pass
procedure TPasLLMJPEGDecoder.DecodeBlockDCFirst(const aComponent:PPasLLMJPEGDecoderComponent;const aBlock:PPasLLMJPEGBlockWords);
var Symbol:TPasLLMInt32;
begin
 Symbol:=DecodeHuffman(@fHuffmanTables[aComponent^.DCTableIndex]);
 if Symbol<>0 then begin
  inc(aComponent^.DCPredictor,ReceiveExtend(Symbol));
 end;
 aBlock^[0]:=TPasLLMInt16(aComponent^.DCPredictor shl fApproximationLow);
end;

// Progressive DC scan, refinement: one more bit of the DC coefficient
procedure TPasLLMJPEGDecoder.DecodeBlockDCRefine(const aBlock:PPasLLMJPEGBlockWords);
begin
 if GetBits(1)<>0 then begin
  aBlock^[0]:=aBlock^[0] or TPasLLMInt16(1 shl fApproximationLow);
 end;
end;

// Progressive AC scan, first pass, with end-of-band runs over several blocks
procedure TPasLLMJPEGDecoder.DecodeBlockACFirst(const aComponent:PPasLLMJPEGDecoderComponent;const aBlock:PPasLLMJPEGBlockWords);
var Symbol,Index,Run,Size:TPasLLMInt32;
    ACTable:PPasLLMJPEGHuffmanTable;
begin
 if fEndOfBandRun>0 then begin
  dec(fEndOfBandRun);
 end else begin
  ACTable:=@fHuffmanTables[4+aComponent^.ACTableIndex];
  Index:=fSpectralStart;
  while Index<=fSpectralEnd do begin
   Symbol:=DecodeHuffman(ACTable);
   Run:=Symbol shr 4;
   Size:=Symbol and 15;
   if Size<>0 then begin
    inc(Index,Run);
    aBlock^[PasLLMJPEGNaturalOrder[Index]]:=TPasLLMInt16(ReceiveExtend(Size) shl fApproximationLow);
   end else begin
    if Run=15 then begin
     inc(Index,15);
    end else begin
     fEndOfBandRun:=1 shl Run;
     if Run<>0 then begin
      inc(fEndOfBandRun,GetBits(Run));
     end;
     dec(fEndOfBandRun);
     break;
    end;
   end;
   inc(Index);
  end;
 end;
end;

// Progressive AC scan, refinement: correction bits for nonzero coefficients and newly nonzero coefficients of
// magnitude one, in the order of libjpeg
procedure TPasLLMJPEGDecoder.DecodeBlockACRefine(const aComponent:PPasLLMJPEGDecoderComponent;const aBlock:PPasLLMJPEGBlockWords);
var Symbol,Index,Run,Size,Positive,Negative,NewValue:TPasLLMInt32;
    ACTable:PPasLLMJPEGHuffmanTable;
    Coefficient:PPasLLMInt16;
begin

 Positive:=1 shl fApproximationLow;
 Negative:=-Positive;
 Index:=fSpectralStart;

 // Coefficients up to the end of band
 if fEndOfBandRun=0 then begin
  ACTable:=@fHuffmanTables[4+aComponent^.ACTableIndex];
  while Index<=fSpectralEnd do begin

   // Next run/size symbol
   Symbol:=DecodeHuffman(ACTable);
   Run:=Symbol shr 4;
   Size:=Symbol and 15;
   NewValue:=0;
   if Size<>0 then begin
    if GetBits(1)<>0 then begin
     NewValue:=Positive;
    end else begin
     NewValue:=Negative;
    end;
   end else begin
    if Run<>15 then begin
     fEndOfBandRun:=1 shl Run;
     if Run<>0 then begin
      inc(fEndOfBandRun,GetBits(Run));
     end;
     break;
    end;
   end;

   // Skip over the run of zero coefficients, refining the nonzero ones on the way
   repeat
    Coefficient:=@aBlock^[PasLLMJPEGNaturalOrder[Index]];
    if Coefficient^<>0 then begin
     if GetBits(1)<>0 then begin
      if (Coefficient^ and Positive)=0 then begin
       if Coefficient^>=0 then begin
        Coefficient^:=TPasLLMInt16(Coefficient^+Positive);
       end else begin
        Coefficient^:=TPasLLMInt16(Coefficient^+Negative);
       end;
      end;
     end;
    end else begin
     dec(Run);
     if Run<0 then begin
      break;
     end;
    end;
    inc(Index);
   until Index>fSpectralEnd;

   // Newly nonzero coefficient
   if NewValue<>0 then begin
    aBlock^[PasLLMJPEGNaturalOrder[Index]]:=TPasLLMInt16(NewValue);
   end;
   inc(Index);

  end;
 end;

 // Correction bits for the rest of a block inside an end-of-band run
 if fEndOfBandRun>0 then begin
  while Index<=fSpectralEnd do begin
   Coefficient:=@aBlock^[PasLLMJPEGNaturalOrder[Index]];
   if Coefficient^<>0 then begin
    if GetBits(1)<>0 then begin
     if (Coefficient^ and Positive)=0 then begin
      if Coefficient^>=0 then begin
       Coefficient^:=TPasLLMInt16(Coefficient^+Positive);
      end else begin
       Coefficient^:=TPasLLMInt16(Coefficient^+Negative);
      end;
     end;
    end;
   end;
   inc(Index);
  end;
  dec(fEndOfBandRun);
 end;

end;

// Decodes the entropy-coded data of the current scan: one component in its own block order, or interleaved MCUs
procedure TPasLLMJPEGDecoder.DecodeScan;
var Index,RestartsToGo,BlockRow,BlockColumn,MCURow,MCUColumn,ScanIndex,VerticalIndex,HorizontalIndex:TPasLLMInt32;
    Component:PPasLLMJPEGDecoderComponent;
begin

 // Start of the scan
 fBitBuffer:=0;
 fBitCount:=0;
 fPaddingBits:=0;
 fUnreadMarker:=0;
 fEndOfBandRun:=0;
 for Index:=0 to fScanCountComponents-1 do begin
  fComponents[fScanComponents[Index]].DCPredictor:=0;
 end;
 RestartsToGo:=fRestartInterval;

 if fScanCountComponents=1 then begin

  // Non-interleaved: each MCU is one block inside the component
  Component:=@fComponents[fScanComponents[0]];
  for BlockRow:=0 to Component^.HeightInBlocks-1 do begin
   for BlockColumn:=0 to Component^.WidthInBlocks-1 do begin
    if fRestartInterval>0 then begin
     if RestartsToGo=0 then begin
      ProcessRestart;
      RestartsToGo:=fRestartInterval;
     end;
     dec(RestartsToGo);
    end;
    DecodeBlock(Component,BlockRow,BlockColumn);
   end;
  end;

 end else begin

  // Interleaved: each MCU holds the blocks of all components of the scan
  for MCURow:=0 to fMCUsPerColumn-1 do begin
   for MCUColumn:=0 to fMCUsPerLine-1 do begin
    if fRestartInterval>0 then begin
     if RestartsToGo=0 then begin
      ProcessRestart;
      RestartsToGo:=fRestartInterval;
     end;
     dec(RestartsToGo);
    end;
    for ScanIndex:=0 to fScanCountComponents-1 do begin
     Component:=@fComponents[fScanComponents[ScanIndex]];
     for VerticalIndex:=0 to Component^.VerticalSampling-1 do begin
      for HorizontalIndex:=0 to Component^.HorizontalSampling-1 do begin
       DecodeBlock(Component,
                   (MCURow*Component^.VerticalSampling)+VerticalIndex,
                   (MCUColumn*Component^.HorizontalSampling)+HorizontalIndex);
      end;
     end;
    end;
   end;
  end;

 end;

end;

// Integer inverse DCT of libjpeg with dequantization, columns then rows, into 8x8 samples
procedure TPasLLMJPEGDecoder.InverseDCT(const aBlock:PPasLLMJPEGBlockWords;const aQuantization:PPasLLMJPEGQuantizationTable;const aOutput:PPasLLMUInt8Array;const aStride:TPasLLMSizeInt);
var Workspace:TPasLLMJPEGBlockIntegers;
    ColumnIndex,RowIndex,Value,
    Temp0,Temp1,Temp2,Temp3,Temp10,Temp11,Temp12,Temp13,
    Term1,Term2,Term3,Term4,Term5:TPasLLMInt32;
    Row:PPasLLMInt32Array;
    Output:PPasLLMUInt8Array;
begin

 // Columns
 for ColumnIndex:=0 to 7 do begin

  if (aBlock^[8+ColumnIndex]=0) and
     (aBlock^[16+ColumnIndex]=0) and
     (aBlock^[24+ColumnIndex]=0) and
     (aBlock^[32+ColumnIndex]=0) and
     (aBlock^[40+ColumnIndex]=0) and
     (aBlock^[48+ColumnIndex]=0) and
     (aBlock^[56+ColumnIndex]=0) then begin

   // Only the DC term: the whole column is constant
   Value:=(TPasLLMInt32(aBlock^[ColumnIndex])*aQuantization^[ColumnIndex]) shl PasLLMJPEGPass1Bits;
   for RowIndex:=0 to 7 do begin
    Workspace[(RowIndex*8)+ColumnIndex]:=Value;
   end;

  end else begin

   // Even part
   Term2:=TPasLLMInt32(aBlock^[16+ColumnIndex])*aQuantization^[16+ColumnIndex];
   Term3:=TPasLLMInt32(aBlock^[48+ColumnIndex])*aQuantization^[48+ColumnIndex];
   Term1:=(Term2+Term3)*PasLLMJPEGFix0541196100;
   Temp2:=Term1+(Term3*(-PasLLMJPEGFix1847759065));
   Temp3:=Term1+(Term2*PasLLMJPEGFix0765366865);
   Term2:=TPasLLMInt32(aBlock^[ColumnIndex])*aQuantization^[ColumnIndex];
   Term3:=TPasLLMInt32(aBlock^[32+ColumnIndex])*aQuantization^[32+ColumnIndex];
   Temp0:=(Term2+Term3) shl PasLLMJPEGConstantBits;
   Temp1:=(Term2-Term3) shl PasLLMJPEGConstantBits;
   Temp10:=Temp0+Temp3;
   Temp13:=Temp0-Temp3;
   Temp11:=Temp1+Temp2;
   Temp12:=Temp1-Temp2;

   // Odd part
   Temp0:=TPasLLMInt32(aBlock^[56+ColumnIndex])*aQuantization^[56+ColumnIndex];
   Temp1:=TPasLLMInt32(aBlock^[40+ColumnIndex])*aQuantization^[40+ColumnIndex];
   Temp2:=TPasLLMInt32(aBlock^[24+ColumnIndex])*aQuantization^[24+ColumnIndex];
   Temp3:=TPasLLMInt32(aBlock^[8+ColumnIndex])*aQuantization^[8+ColumnIndex];
   Term1:=Temp0+Temp3;
   Term2:=Temp1+Temp2;
   Term3:=Temp0+Temp2;
   Term4:=Temp1+Temp3;
   Term5:=(Term3+Term4)*PasLLMJPEGFix1175875602;
   Temp0:=Temp0*PasLLMJPEGFix0298631336;
   Temp1:=Temp1*PasLLMJPEGFix2053119869;
   Temp2:=Temp2*PasLLMJPEGFix3072711026;
   Temp3:=Temp3*PasLLMJPEGFix1501321110;
   Term1:=Term1*(-PasLLMJPEGFix0899976223);
   Term2:=Term2*(-PasLLMJPEGFix2562915447);
   Term3:=(Term3*(-PasLLMJPEGFix1961570560))+Term5;
   Term4:=(Term4*(-PasLLMJPEGFix0390180644))+Term5;
   inc(Temp0,Term1+Term3);
   inc(Temp1,Term2+Term4);
   inc(Temp2,Term2+Term3);
   inc(Temp3,Term1+Term4);

   // Output stage
   Workspace[ColumnIndex]:=Descale(Temp10+Temp3,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);
   Workspace[56+ColumnIndex]:=Descale(Temp10-Temp3,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);
   Workspace[8+ColumnIndex]:=Descale(Temp11+Temp2,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);
   Workspace[48+ColumnIndex]:=Descale(Temp11-Temp2,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);
   Workspace[16+ColumnIndex]:=Descale(Temp12+Temp1,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);
   Workspace[40+ColumnIndex]:=Descale(Temp12-Temp1,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);
   Workspace[24+ColumnIndex]:=Descale(Temp13+Temp0,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);
   Workspace[32+ColumnIndex]:=Descale(Temp13-Temp0,PasLLMJPEGConstantBits-PasLLMJPEGPass1Bits);

  end;

 end;

 // Rows
 for RowIndex:=0 to 7 do begin

  Row:=@Workspace[RowIndex*8];
  Output:=@aOutput^[TPasLLMSizeInt(RowIndex)*aStride];
  if (Row^[1]=0) and
     (Row^[2]=0) and
     (Row^[3]=0) and
     (Row^[4]=0) and
     (Row^[5]=0) and
     (Row^[6]=0) and
     (Row^[7]=0) then begin

   // Only the DC term: the whole row is constant
   FillChar(Output^[0],8,fRangeLimit[Descale(Row^[0],PasLLMJPEGPass1Bits+3) and (PasLLMJPEGRangeLimitSize-1)]);

  end else begin

   // Even part
   Term2:=Row^[2];
   Term3:=Row^[6];
   Term1:=(Term2+Term3)*PasLLMJPEGFix0541196100;
   Temp2:=Term1+(Term3*(-PasLLMJPEGFix1847759065));
   Temp3:=Term1+(Term2*PasLLMJPEGFix0765366865);
   Temp0:=(Row^[0]+Row^[4]) shl PasLLMJPEGConstantBits;
   Temp1:=(Row^[0]-Row^[4]) shl PasLLMJPEGConstantBits;
   Temp10:=Temp0+Temp3;
   Temp13:=Temp0-Temp3;
   Temp11:=Temp1+Temp2;
   Temp12:=Temp1-Temp2;

   // Odd part
   Temp0:=Row^[7];
   Temp1:=Row^[5];
   Temp2:=Row^[3];
   Temp3:=Row^[1];
   Term1:=Temp0+Temp3;
   Term2:=Temp1+Temp2;
   Term3:=Temp0+Temp2;
   Term4:=Temp1+Temp3;
   Term5:=(Term3+Term4)*PasLLMJPEGFix1175875602;
   Temp0:=Temp0*PasLLMJPEGFix0298631336;
   Temp1:=Temp1*PasLLMJPEGFix2053119869;
   Temp2:=Temp2*PasLLMJPEGFix3072711026;
   Temp3:=Temp3*PasLLMJPEGFix1501321110;
   Term1:=Term1*(-PasLLMJPEGFix0899976223);
   Term2:=Term2*(-PasLLMJPEGFix2562915447);
   Term3:=(Term3*(-PasLLMJPEGFix1961570560))+Term5;
   Term4:=(Term4*(-PasLLMJPEGFix0390180644))+Term5;
   inc(Temp0,Term1+Term3);
   inc(Temp1,Term2+Term4);
   inc(Temp2,Term2+Term3);
   inc(Temp3,Term1+Term4);

   // Output stage with range limiting
   Output^[0]:=fRangeLimit[Descale(Temp10+Temp3,(PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits)+3) and (PasLLMJPEGRangeLimitSize-1)];
   Output^[7]:=fRangeLimit[Descale(Temp10-Temp3,(PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits)+3) and (PasLLMJPEGRangeLimitSize-1)];
   Output^[1]:=fRangeLimit[Descale(Temp11+Temp2,(PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits)+3) and (PasLLMJPEGRangeLimitSize-1)];
   Output^[6]:=fRangeLimit[Descale(Temp11-Temp2,(PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits)+3) and (PasLLMJPEGRangeLimitSize-1)];
   Output^[2]:=fRangeLimit[Descale(Temp12+Temp1,(PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits)+3) and (PasLLMJPEGRangeLimitSize-1)];
   Output^[5]:=fRangeLimit[Descale(Temp12-Temp1,(PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits)+3) and (PasLLMJPEGRangeLimitSize-1)];
   Output^[3]:=fRangeLimit[Descale(Temp13+Temp0,(PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits)+3) and (PasLLMJPEGRangeLimitSize-1)];
   Output^[4]:=fRangeLimit[Descale(Temp13-Temp0,(PasLLMJPEGConstantBits+PasLLMJPEGPass1Bits)+3) and (PasLLMJPEGRangeLimitSize-1)];

  end;

 end;

end;

// Computes the samples of all components with the inverse DCT and chooses their upsampling like libjpeg
procedure TPasLLMJPEGDecoder.TransformComponents;
var ComponentIndex,BlockRow,BlockColumn:TPasLLMInt32;
    Component:PPasLLMJPEGDecoderComponent;
    ZeroTable:TPasLLMJPEGQuantizationTable;
    Quantization:PPasLLMJPEGQuantizationTable;
begin
 FillChar(ZeroTable,SizeOf(ZeroTable),#0);
 for ComponentIndex:=0 to fCountComponents-1 do begin

  // Coefficients of a component without any scan stay zero
  Component:=@fComponents[ComponentIndex];
  if length(Component^.Coefficients)=0 then begin
   SetLength(Component^.Coefficients,(TPasLLMSizeInt(Component^.BlocksPerLine)*Component^.BlocksPerColumn)*PasLLMJPEGBlockSize);
  end;
  if Component^.QuantizationLatched then begin
   Quantization:=@Component^.QuantizationTable;
  end else begin
   Quantization:=@ZeroTable;
  end;

  // Samples of the blocks inside the component
  Component^.SampleStride:=TPasLLMSizeInt(Component^.WidthInBlocks)*8;
  SetLength(Component^.Samples,(Component^.SampleStride*Component^.HeightInBlocks)*8);
  for BlockRow:=0 to Component^.HeightInBlocks-1 do begin
   for BlockColumn:=0 to Component^.WidthInBlocks-1 do begin
    InverseDCT(@Component^.Coefficients[((TPasLLMSizeInt(BlockRow)*Component^.BlocksPerLine)+BlockColumn)*PasLLMJPEGBlockSize],
               Quantization,
               @Component^.Samples[((TPasLLMSizeInt(BlockRow)*8)*Component^.SampleStride)+(BlockColumn*8)],
               Component^.SampleStride);
   end;
  end;
  Component^.Coefficients:=nil;

  // Upsampling method
  Component^.HorizontalExpansion:=1;
  Component^.VerticalExpansion:=1;
  if (Component^.HorizontalSampling=fMaximumHorizontalSampling) and
     (Component^.VerticalSampling=fMaximumVerticalSampling) then begin
   Component^.UpsampleMethod:=TPasLLMJPEGUpsampleMethod.FullSize;
  end else if ((Component^.HorizontalSampling*2)=fMaximumHorizontalSampling) and
              (Component^.VerticalSampling=fMaximumVerticalSampling) then begin
   if Component^.Width>2 then begin
    Component^.UpsampleMethod:=TPasLLMJPEGUpsampleMethod.H2V1Fancy;
   end else begin
    Component^.UpsampleMethod:=TPasLLMJPEGUpsampleMethod.H2V1Box;
   end;
  end else if (Component^.HorizontalSampling=fMaximumHorizontalSampling) and
              ((Component^.VerticalSampling*2)=fMaximumVerticalSampling) then begin
   Component^.UpsampleMethod:=TPasLLMJPEGUpsampleMethod.H1V2Fancy;
  end else if ((Component^.HorizontalSampling*2)=fMaximumHorizontalSampling) and
              ((Component^.VerticalSampling*2)=fMaximumVerticalSampling) then begin
   if Component^.Width>2 then begin
    Component^.UpsampleMethod:=TPasLLMJPEGUpsampleMethod.H2V2Fancy;
   end else begin
    Component^.UpsampleMethod:=TPasLLMJPEGUpsampleMethod.H2V2Box;
   end;
  end else if ((fMaximumHorizontalSampling mod Component^.HorizontalSampling)=0) and
              ((fMaximumVerticalSampling mod Component^.VerticalSampling)=0) then begin
   Component^.UpsampleMethod:=TPasLLMJPEGUpsampleMethod.Replicate;
   Component^.HorizontalExpansion:=fMaximumHorizontalSampling div Component^.HorizontalSampling;
   Component^.VerticalExpansion:=fMaximumVerticalSampling div Component^.VerticalSampling;
  end else begin
   Fail;
  end;
  SetLength(Component^.RowBuffer,fWidth+16);

 end;
end;

// Returns one row of a component at full resolution, upsampled like libjpeg: triangle filters for 2:1 factors
// with the image edge rows and columns repeated, box filters for narrow components, replication otherwise
function TPasLLMJPEGDecoder.UpsampleRow(const aComponent:PPasLLMJPEGDecoderComponent;const aRow:TPasLLMInt32):PPasLLMUInt8Array;
var Near,Far,Output:PPasLLMUInt8Array;
    InputRow,FarRow,Column,Width,ThisSum,NextSum,LastSum,Value,Bias,Expansion:TPasLLMInt32;
begin
 Output:=@aComponent^.RowBuffer[0];
 Width:=aComponent^.Width;
 case aComponent^.UpsampleMethod of
  TPasLLMJPEGUpsampleMethod.FullSize:begin
   Output:=@aComponent^.Samples[TPasLLMSizeInt(aRow)*aComponent^.SampleStride];
  end;
  TPasLLMJPEGUpsampleMethod.H2V1Fancy:begin
   Near:=@aComponent^.Samples[TPasLLMSizeInt(aRow)*aComponent^.SampleStride];
   Output^[0]:=Near^[0];
   Output^[1]:=(((Near^[0]*3)+Near^[1])+2) shr 2;
   for Column:=1 to Width-2 do begin
    Value:=Near^[Column]*3;
    Output^[Column*2]:=((Value+Near^[Column-1])+1) shr 2;
    Output^[(Column*2)+1]:=((Value+Near^[Column+1])+2) shr 2;
   end;
   Output^[(Width-1)*2]:=(((Near^[Width-1]*3)+Near^[Width-2])+1) shr 2;
   Output^[((Width-1)*2)+1]:=Near^[Width-1];
  end;
  TPasLLMJPEGUpsampleMethod.H2V1Box,TPasLLMJPEGUpsampleMethod.H2V2Box:begin
   if aComponent^.UpsampleMethod=TPasLLMJPEGUpsampleMethod.H2V2Box then begin
    InputRow:=aRow shr 1;
   end else begin
    InputRow:=aRow;
   end;
   Near:=@aComponent^.Samples[TPasLLMSizeInt(InputRow)*aComponent^.SampleStride];
   for Column:=0 to Width-1 do begin
    Output^[Column*2]:=Near^[Column];
    Output^[(Column*2)+1]:=Near^[Column];
   end;
  end;
  TPasLLMJPEGUpsampleMethod.H1V2Fancy,TPasLLMJPEGUpsampleMethod.H2V2Fancy:begin

   // Nearer row and the next nearer row above or below it
   InputRow:=aRow shr 1;
   if (aRow and 1)=0 then begin
    FarRow:=InputRow-1;
    if FarRow<0 then begin
     FarRow:=0;
    end;
    Bias:=1;
   end else begin
    FarRow:=InputRow+1;
    if FarRow>=aComponent^.Height then begin
     FarRow:=aComponent^.Height-1;
    end;
    Bias:=2;
   end;
   Near:=@aComponent^.Samples[TPasLLMSizeInt(InputRow)*aComponent^.SampleStride];
   Far:=@aComponent^.Samples[TPasLLMSizeInt(FarRow)*aComponent^.SampleStride];

   if aComponent^.UpsampleMethod=TPasLLMJPEGUpsampleMethod.H1V2Fancy then begin

    // Vertical triangle filter
    for Column:=0 to Width-1 do begin
     Output^[Column]:=(((Near^[Column]*3)+Far^[Column])+Bias) shr 2;
    end;

   end else begin

    // Vertical then horizontal triangle filter
    ThisSum:=(Near^[0]*3)+Far^[0];
    NextSum:=(Near^[1]*3)+Far^[1];
    Output^[0]:=((ThisSum*4)+8) shr 4;
    Output^[1]:=(((ThisSum*3)+NextSum)+7) shr 4;
    LastSum:=ThisSum;
    ThisSum:=NextSum;
    for Column:=2 to Width-1 do begin
     NextSum:=(Near^[Column]*3)+Far^[Column];
     Output^[(Column-1)*2]:=(((ThisSum*3)+LastSum)+8) shr 4;
     Output^[((Column-1)*2)+1]:=(((ThisSum*3)+NextSum)+7) shr 4;
     LastSum:=ThisSum;
     ThisSum:=NextSum;
    end;
    Output^[(Width-1)*2]:=(((ThisSum*3)+LastSum)+8) shr 4;
    Output^[((Width-1)*2)+1]:=((ThisSum*4)+7) shr 4;

   end;

  end;
  TPasLLMJPEGUpsampleMethod.Replicate:begin
   Near:=@aComponent^.Samples[TPasLLMSizeInt(aRow div aComponent^.VerticalExpansion)*aComponent^.SampleStride];
   Expansion:=aComponent^.HorizontalExpansion;
   for Column:=0 to (((fWidth+Expansion)-1) div Expansion)-1 do begin
    for Value:=0 to Expansion-1 do begin
     Output^[(Column*Expansion)+Value]:=Near^[Column];
    end;
   end;
  end;
  else begin
  end;
 end;
 result:=Output;
end;

// Color space of three components like libjpeg: JFIF means YCbCr, else an Adobe transform of zero or the
// component IDs R, G, B mean RGB
function TPasLLMJPEGDecoder.ColorSpace:TPasLLMJPEGColorSpace;
begin
 if fCountComponents=1 then begin
  result:=TPasLLMJPEGColorSpace.Greyscale;
 end else if fSawJFIF then begin
  result:=TPasLLMJPEGColorSpace.YCbCr;
 end else if fSawAdobe then begin
  if fAdobeTransform=0 then begin
   result:=TPasLLMJPEGColorSpace.RGB;
  end else begin
   result:=TPasLLMJPEGColorSpace.YCbCr;
  end;
 end else if (fComponents[0].ID=82) and (fComponents[1].ID=71) and (fComponents[2].ID=66) then begin
  result:=TPasLLMJPEGColorSpace.RGB;
 end else begin
  result:=TPasLLMJPEGColorSpace.YCbCr;
 end;
end;

// Upsamples and converts all rows into RGBA8
procedure TPasLLMJPEGDecoder.ConvertToRGBA(const aImageData:PPasLLMUInt8Array);
var RowIndex,Column,Luma:TPasLLMInt32;
    Space:TPasLLMJPEGColorSpace;
    Row0,Row1,Row2,Output:PPasLLMUInt8Array;
begin
 Space:=ColorSpace;
 for RowIndex:=0 to fHeight-1 do begin

  Output:=@aImageData^[(TPasLLMSizeInt(RowIndex)*fWidth)*4];
  Row0:=UpsampleRow(@fComponents[0],RowIndex);
  if fCountComponents=3 then begin
   Row1:=UpsampleRow(@fComponents[1],RowIndex);
   Row2:=UpsampleRow(@fComponents[2],RowIndex);
  end else begin
   Row1:=Row0;
   Row2:=Row0;
  end;

  case Space of
   TPasLLMJPEGColorSpace.YCbCr:begin
    for Column:=0 to fWidth-1 do begin
     Luma:=Row0^[Column];
     Output^[Column*4]:=ClampToByte(Luma+fCrToRed[Row2^[Column]]);
     Output^[(Column*4)+1]:=ClampToByte(Luma+ShiftRight(fCbToGreen[Row1^[Column]]+fCrToGreen[Row2^[Column]],16));
     Output^[(Column*4)+2]:=ClampToByte(Luma+fCbToBlue[Row1^[Column]]);
     Output^[(Column*4)+3]:=255;
    end;
   end;
   else begin
    for Column:=0 to fWidth-1 do begin
     Output^[Column*4]:=Row0^[Column];
     Output^[(Column*4)+1]:=Row1^[Column];
     Output^[(Column*4)+2]:=Row2^[Column];
     Output^[(Column*4)+3]:=255;
    end;
   end;
  end;

 end;
end;

// Parses the markers, decodes all scans and converts the image; returns false for invalid or unsupported data
function TPasLLMJPEGDecoder.Decode(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;out aImageWidth,aImageHeight:TPasLLMInt32;const aHeaderOnly:boolean):boolean;
var Marker:TPasLLMInt32;
    Done:boolean;
begin

 result:=false;
 aImageData:=nil;
 aImageWidth:=0;
 aImageHeight:=0;
 fData:=aData;
 fDataSize:=aDataSize;
 if (not assigned(fData)) or (fDataSize<4) or (fData^[0]<>$ff) or (fData^[1]<>$d8) then begin
  exit;
 end;
 fPosition:=2;

 try

  // Markers up to the end of the image
  Done:=false;
  repeat
   Marker:=NextMarker;
   case Marker of
    0,$d9:begin
     Done:=true;
    end;
    $c0,$c1:begin
     ReadFrame(false);
     if aHeaderOnly then begin
      aImageWidth:=fWidth;
      aImageHeight:=fHeight;
      result:=true;
      exit;
     end;
    end;
    $c2:begin
     ReadFrame(true);
     if aHeaderOnly then begin
      aImageWidth:=fWidth;
      aImageHeight:=fHeight;
      result:=true;
      exit;
     end;
    end;
    $c3,$c5..$c7,$c9..$cb,$cd..$cf:begin
     // Lossless, hierarchical and arithmetic-coded frames
     Fail;
    end;
    $c4:begin
     ReadHuffmanTables;
    end;
    $d8:begin
     Fail;
    end;
    $da:begin
     ReadScan;
    end;
    $db:begin
     ReadQuantizationTables;
    end;
    $dd:begin
     ReadRestartInterval;
    end;
    $e0:begin
     ReadApplication0;
    end;
    $ee:begin
     ReadApplication14;
    end;
    $01,$d0..$d7:begin
     // Markers without a segment
    end;
    $cc,$dc,$de,$df,$e1..$ed,$ef,$fe:begin
     SkipSegment;
    end;
    else begin
     Fail;
    end;
   end;
  until Done;

  // Pixels
  if (not fFrameSeen) or (fScansDecoded=0) then begin
   exit;
  end;
  TransformComponents;
  SetLength(aImageData,(TPasLLMSizeInt(fWidth)*fHeight)*4);
  ConvertToRGBA(@aImageData[0]);
  aImageWidth:=fWidth;
  aImageHeight:=fHeight;
  result:=true;

 except
  on EPasLLMJPEGDecoder do begin
   aImageData:=nil;
   aImageWidth:=0;
   aImageHeight:=0;
   result:=false;
  end;
 end;

end;

{$ifndef PasLLMPureImageCodecs}
// Decodes with the TurboJPEG library
function LoadWithTurboJPEG(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;out aImageWidth,aImageHeight:TPasLLMInt32;const aHeaderOnly:boolean):boolean;
var Handle:TPasLLMPointer;
    Width,Height,Subsampling:TPasLLMInt32;
begin
 result:=false;
 aImageData:=nil;
 aImageWidth:=0;
 aImageHeight:=0;
 Handle:=TurboJPEGInitDecompress;
 if assigned(Handle) then begin
  try
   if TurboJPEGDecompressHeader2(Handle,aData,aDataSize,Width,Height,Subsampling)>=0 then begin
    if (Width>0) and (Height>0) and ((TPasLLMInt64(Width)*Height)<=(high(TPasLLMSizeInt) div 8)) then begin
     aImageWidth:=Width;
     aImageHeight:=Height;
     if aHeaderOnly then begin
      result:=true;
     end else begin
      SetLength(aImageData,(TPasLLMSizeInt(Width)*Height)*4);
      if TurboJPEGDecompress2(Handle,aData,aDataSize,@aImageData[0],Width,0,Height,PasLLMTurboJPEGPixelFormatRGBA,PasLLMTurboJPEGFlagFastDCT)>=0 then begin
       result:=true;
      end else begin
       aImageData:=nil;
       aImageWidth:=0;
       aImageHeight:=0;
      end;
     end;
    end;
   end;
  finally
   TurboJPEGDestroy(Handle);
  end;
 end;
end;

{$ifdef fpc}
// Decodes with the JPEG reader of FPImage
function LoadWithFPImage(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;out aImageWidth,aImageHeight:TPasLLMInt32):boolean;
var Image:TFPMemoryImage;
    Reader:TFPReaderJPEG;
    Stream:TMemoryStream;
    PixelX,PixelY:TPasLLMInt32;
    Color:TFPColor;
    Output:PPasLLMUInt8Array;
begin
 result:=false;
 aImageData:=nil;
 aImageWidth:=0;
 aImageHeight:=0;
 try
  Stream:=TMemoryStream.Create;
  try
   Stream.WriteBuffer(aData^,aDataSize);
   Stream.Seek(0,soBeginning);
   Image:=TFPMemoryImage.Create(0,0);
   try
    Reader:=TFPReaderJPEG.Create;
    try

     // Decode
     Image.LoadFromStream(Stream,Reader);
     if (Image.Width<=0) or (Image.Height<=0) then begin
      exit;
     end;

     // Copy the pixels with full alpha
     SetLength(aImageData,(TPasLLMSizeInt(Image.Width)*Image.Height)*4);
     for PixelY:=0 to Image.Height-1 do begin
      Output:=@aImageData[(TPasLLMSizeInt(PixelY)*Image.Width)*4];
      for PixelX:=0 to Image.Width-1 do begin
       Color:=Image.Colors[PixelX,PixelY];
       Output^[PixelX*4]:=Color.Red shr 8;
       Output^[(PixelX*4)+1]:=Color.Green shr 8;
       Output^[(PixelX*4)+2]:=Color.Blue shr 8;
       Output^[(PixelX*4)+3]:=255;
      end;
     end;
     aImageWidth:=Image.Width;
     aImageHeight:=Image.Height;
     result:=true;

    finally
     FreeAndNil(Reader);
    end;
   finally
    FreeAndNil(Image);
   end;
  finally
   FreeAndNil(Stream);
  end;
 except
  on EOutOfMemory do begin
   raise;
  end;
  on Exception do begin
   aImageData:=nil;
   aImageWidth:=0;
   aImageHeight:=0;
   result:=false;
  end;
 end;
end;
{$endif}
{$endif}

function PasLLMLoadJPEGImage(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;out aImageWidth,aImageHeight:TPasLLMInt32;const aHeaderOnly:boolean;const aUseExternalLibraries:boolean):boolean;
var Decoder:TPasLLMJPEGDecoder;
begin

 result:=false;
 aImageData:=nil;
 aImageWidth:=0;
 aImageHeight:=0;
 if (not assigned(aData)) or (aDataSize<4) or (PPasLLMUInt8Array(aData)^[0]<>$ff) or (PPasLLMUInt8Array(aData)^[1]<>$d8) then begin
  exit;
 end;

 // External decoders where available; a file they reject goes to the own decoder
 {$ifndef PasLLMPureImageCodecs}
 if aUseExternalLibraries then begin
  if assigned(TurboJPEGInitDecompress) and
     assigned(TurboJPEGDestroy) and
     assigned(TurboJPEGDecompressHeader2) and
     assigned(TurboJPEGDecompress2) then begin
   if LoadWithTurboJPEG(aData,aDataSize,aImageData,aImageWidth,aImageHeight,aHeaderOnly) then begin
    result:=true;
    exit;
   end;
  end else begin
   {$ifdef fpc}
   if not aHeaderOnly then begin
    if LoadWithFPImage(aData,aDataSize,aImageData,aImageWidth,aImageHeight) then begin
     result:=true;
     exit;
    end;
   end;
   {$endif}
  end;
 end;
 {$endif}

 // Own decoder
 Decoder:=TPasLLMJPEGDecoder.Create;
 try
  result:=Decoder.Decode(aData,aDataSize,aImageData,aImageWidth,aImageHeight,aHeaderOnly);
 finally
  FreeAndNil(Decoder);
 end;

end;

function PasLLMSaveJPEGImage(const aImageData:TPasLLMPointer;const aImageWidth,aImageHeight:TPasLLMInt32;out aDestData:TPasLLMUInt8DynamicArray;const aQuality:TPasLLMInt32;const aFast:boolean;const aChromaSubsampling:TPasLLMInt32;const aLibJPEGCompatible:boolean):boolean;
var Encoder:TPasLLMJPEGEncoder;
begin
 aDestData:=nil;
 Encoder:=TPasLLMJPEGEncoder.Create;
 try
  Encoder.LibJPEGCompatible:=aLibJPEGCompatible;
  result:=Encoder.Encode(aImageData,aImageWidth,aImageHeight,aQuality,aDestData,aFast,aChromaSubsampling);
 finally
  FreeAndNil(Encoder);
 end;
end;

{$ifndef PasLLMPureImageCodecs}
// Loads the TurboJPEG library under one of its usual names
procedure LoadTurboJPEG;
const LibraryNames:array[0..{$if defined(Windows)}2{$elseif defined(Darwin) or defined(MACOS)}1{$else}2{$ifend}] of string=
       (
        {$if defined(Windows)}
        {$ifdef cpu386}'turbojpeg32.dll'{$else}'turbojpeg64.dll'{$endif},
        'turbojpeg.dll',
        'libturbojpeg.dll'
        {$elseif defined(Darwin) or defined(MACOS)}
        'libturbojpeg.0.dylib',
        'libturbojpeg.dylib'
        {$else}
        'libturbojpeg.so.0',
        'libturbojpeg.so',
        'turbojpeg.so'
        {$ifend}
       );
var Index:TPasLLMInt32;
begin
 for Index:=0 to length(LibraryNames)-1 do begin
  TurboJPEGLibrary:=LoadLibrary(PChar(LibraryNames[Index]));
  if TurboJPEGLibrary<>0 then begin
   break;
  end;
 end;
 if TurboJPEGLibrary<>0 then begin
  TurboJPEGInitDecompress:=GetProcAddress(TurboJPEGLibrary,'tjInitDecompress');
  TurboJPEGDestroy:=GetProcAddress(TurboJPEGLibrary,'tjDestroy');
  TurboJPEGDecompressHeader2:=GetProcAddress(TurboJPEGLibrary,'tjDecompressHeader2');
  TurboJPEGDecompress2:=GetProcAddress(TurboJPEGLibrary,'tjDecompress2');
 end;
end;

procedure UnloadTurboJPEG;
begin
 TurboJPEGInitDecompress:=nil;
 TurboJPEGDestroy:=nil;
 TurboJPEGDecompressHeader2:=nil;
 TurboJPEGDecompress2:=nil;
 if TurboJPEGLibrary<>0 then begin
  FreeLibrary(TurboJPEGLibrary);
  TurboJPEGLibrary:=0;
 end;
end;

initialization
 LoadTurboJPEG;
finalization
 UnloadTurboJPEG;
{$endif}
end.
