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
unit PasLLM.Types;
{$i PasLLM.inc}

interface

type PPPasLLMInt8=^PPasLLMInt8;
     PPasLLMInt8=^TPasLLMInt8;
     TPasLLMInt8={$ifdef fpc}Int8{$else}shortint{$endif};

     PPPasLLMInt8Array=^PPasLLMInt8Array;
     PPasLLMInt8Array=^TPasLLMInt8Array;
     TPasLLMInt8Array=array[0..65535] of TPasLLMInt8;

     PPPasLLMUInt8=^PPasLLMUInt8;
     PPasLLMUInt8=^TPasLLMUInt8;
     TPasLLMUInt8={$ifdef fpc}UInt8{$else}byte{$endif};

     PPPasLLMUInt8Array=^PPasLLMUInt8Array;
     PPasLLMUInt8Array=^TPasLLMUInt8Array;
     TPasLLMUInt8Array=array[0..65535] of TPasLLMUInt8;

     TPasLLMUInt8DynamicArray=array of TPasLLMUInt8;

     PPPasLLMInt16=^PPasLLMInt16;
     PPasLLMInt16=^TPasLLMInt16;
     TPasLLMInt16={$ifdef fpc}Int16{$else}smallint{$endif};

     PPPasLLMUInt16=^PPasLLMUInt16;
     PPasLLMUInt16=^TPasLLMUInt16;
     TPasLLMUInt16={$ifdef fpc}UInt16{$else}word{$endif};

     PPPasLLMUInt16Array=^PPasLLMUInt16Array;
     PPasLLMUInt16Array=^TPasLLMUInt16Array;
     TPasLLMUInt16Array=array[0..65535] of TPasLLMUInt16;

     TPasLLMUInt16DynamicArray=array of TPasLLMUInt16;

     PPPasLLMInt32=^PPasLLMInt32;
     PPasLLMInt32=^TPasLLMInt32;
     TPasLLMInt32={$ifdef fpc}Int32{$else}longint{$endif};

     TPasLLMInt32Array=array[0..65535] of TPasLLMInt32;
     PPasLLMInt32Array=^TPasLLMInt32Array;
     PPPasLLMInt32Array=^PPasLLMInt32Array;

     TPasLLMInt32DynamicArray=array of TPasLLMInt32;
     TPasLLMCountProgress=procedure(const aCompleted,aTotal:TPasLLMInt32) of object;

     PPPasLLMUInt32=^PPasLLMUInt32;
     PPasLLMUInt32=^TPasLLMUInt32;
     TPasLLMUInt32={$ifdef fpc}UInt32{$else}longword{$endif};

     PPPasLLMUInt32Array=^PPasLLMUInt32Array;
     PPasLLMUInt32Array=^TPasLLMUInt32Array;
     TPasLLMUInt32Array=array[0..65535] of TPasLLMUInt32;

     TPasLLMUInt32DynamicArray=array of TPasLLMUInt32;

     PPPasLLMInt64=^PPasLLMInt64;
     PPasLLMInt64=^TPasLLMInt64;
     TPasLLMInt64=Int64;

     PPPasLLMUInt64=^PPasLLMUInt64;
     PPasLLMUInt64=^TPasLLMUInt64;
     TPasLLMUInt64=UInt64;

     PPPasLLMUInt64Array=^PPasLLMUInt64Array;
     PPasLLMUInt64Array=^TPasLLMUInt64Array;
     TPasLLMUInt64Array=array[0..65535] of TPasLLMUInt64;

     TPasLLMUInt64DynamicArray=array of TPasLLMUInt64;

     PPPasLLMChar=^PAnsiChar;
     PPasLLMChar=PAnsiChar;
     TPasLLMChar=AnsiChar;

     PPPasLLMRawByteChar=^PAnsiChar;
     PPasLLMRawByteChar=PAnsiChar;
     TPasLLMRawByteChar=AnsiChar;

     PPPasLLMUTF16Char=^PWideChar;
     PPasLLMUTF16Char=PWideChar;
     TPasLLMUTF16Char=WideChar;

     PPPasLLMPointer=^PPasLLMPointer;
     PPasLLMPointer=^TPasLLMPointer;
     TPasLLMPointer=Pointer;

     PPPasLLMPointers=^PPasLLMPointers;
     PPasLLMPointers=^TPasLLMPointers;
     TPasLLMPointers=array[0..65535] of TPasLLMPointer;

     PPPasLLMVoid=^PPasLLMVoid;
     PPasLLMVoid=TPasLLMPointer;

     PPPasLLMFloat=^PPasLLMFloat;
     PPasLLMFloat=^TPasLLMFloat;
     TPasLLMFloat=Single;

     PPPasLLMFloatArray=^PPasLLMFloatArray;
     PPasLLMFloatArray=^TPasLLMFloatArray;
     TPasLLMFloatArray=array[0..65535] of TPasLLMFloat;

     TPasLLMFloatDynamicArray=array of TPasLLMFloat;
     PPasLLMFloatDynamicArray=^TPasLLMFloatDynamicArray;

     TPasLLMFloatDynamicArrayDynamicArray=array of TPasLLMFloatDynamicArray;

     TPPasLLMFloatArrayDynamicArray=array of PPasLLMFloatArray;

     TPasLLMFloats=array of TPasLLMFloat;

     PPPasLLMDouble=^PPasLLMDouble;
     PPasLLMDouble=^TPasLLMDouble;
     TPasLLMDouble=Double;

     PPPasLLMPtrUInt=^PPasLLMPtrUInt;
     PPPasLLMPtrInt=^PPasLLMPtrInt;
     PPasLLMPtrUInt=^TPasLLMPtrUInt;
     PPasLLMPtrInt=^TPasLLMPtrInt;
{$ifdef fpc}
     TPasLLMPtrUInt=PtrUInt;
     TPasLLMPtrInt=PtrInt;
 {$undef OldDelphi}
{$else}
 {$ifdef conditionalexpressions}
  {$if CompilerVersion>=23.0}
   {$undef OldDelphi}
     TPasLLMPtrUInt=NativeUInt;
     TPasLLMPtrInt=NativeInt;
  {$else}
   {$define OldDelphi}
  {$ifend}
 {$else}
  {$define OldDelphi}
 {$endif}
{$endif}
{$ifdef OldDelphi}
{$ifdef cpu64}
     TPasLLMPtrUInt=uint64;
     TPasLLMPtrInt=int64;
{$else}
     TPasLLMPtrUInt=longword;
     TPasLLMPtrInt=longint;
{$endif}
{$endif}

     PPPasLLMSizeUInt=^PPasLLMSizeUInt;
     PPasLLMSizeUInt=^TPasLLMSizeUInt;
     TPasLLMSizeUInt=TPasLLMPtrUInt;

     PPPasLLMSizeInt=^PPasLLMSizeInt;
     PPasLLMSizeInt=^TPasLLMSizeInt;
     TPasLLMSizeInt=TPasLLMPtrInt;

     PPPasLLMNativeUInt=^PPasLLMNativeUInt;
     PPasLLMNativeUInt=^TPasLLMNativeUInt;
     TPasLLMNativeUInt=TPasLLMPtrUInt;

     PPPasLLMNativeInt=^PPasLLMNativeInt;
     PPasLLMNativeInt=^TPasLLMNativeInt;
     TPasLLMNativeInt=TPasLLMPtrInt;

     PPPasLLMSize=^PPasLLMSizeUInt;
     PPasLLMSize=^TPasLLMSizeUInt;
     TPasLLMSize=TPasLLMPtrUInt;

     PPPasLLMPtrDiff=^PPasLLMPtrDiff;
     PPasLLMPtrDiff=^TPasLLMPtrDiff;
     TPasLLMPtrDiff=TPasLLMPtrInt;

     PPPasLLMRawByteString=^PPasLLMRawByteString;
     PPasLLMRawByteString=^TPasLLMRawByteString;
     TPasLLMRawByteString={$if declared(RawByteString)}RawByteString{$else}AnsiString{$ifend};

     PPPasLLMUTF8String=^PPasLLMUTF8String;
     PPasLLMUTF8String=^TPasLLMUTF8String;
     TPasLLMUTF8String={$if declared(UTF8String)}UTF8String{$else}AnsiString{$ifend};

     TPasLLMUTF8StringDynamicArray=array of TPasLLMUTF8String;

     PPPasLLMUTF16String=^PPasLLMUTF16String;
     PPasLLMUTF16String=^TPasLLMUTF16String;
     TPasLLMUTF16String={$if declared(UnicodeString)}UnicodeString{$else}WideString{$ifend};

implementation

end.
